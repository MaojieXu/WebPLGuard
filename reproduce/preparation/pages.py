"""Prepare page-level Markdown and injection labels from the pair manifest."""

from collections import Counter
from contextlib import ExitStack
from html import unescape
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unicodedata

import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from . import labels
from .dataset import read_manifest
from .parallel import ordered_work

COMMENT = '<!-- prompt_injection --> '
SPANS = pa.list_(pa.struct([('line_id', pa.int32()), ('start_char', pa.int32()), ('end_char', pa.int32())]))
SCHEMA = pa.schema([
    ('pair_id', pa.string()), ('group_id', pa.string()), ('entry_id', pa.string()),
    ('split', pa.string()), ('arm', pa.string()), ('benign_task', pa.string()),
    ('content_markdown', pa.large_string()), ('annotated_markdown', pa.large_string()),
    ('original_line_numbers', pa.list_(pa.int32())), ('prompt_injection_lines', pa.list_(pa.int32())),
    ('evidence_spans', SPANS), ('unmapped_evidence_lines', pa.list_(pa.int32())),
    ('source_fragment_count', pa.int32()), ('localization_status', pa.string()),
    ('localization_error', pa.string()),
])


def clean_page(text):
    """Remove blank lines and preserve the original source line numbers."""
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    retained, line_numbers = [], []
    original = 1
    for chunk in re.findall(r'[^\n]*\n|[^\n]+$', text):
        count = len(chunk.splitlines())
        if chunk.strip():
            retained.append(chunk)
            line_numbers.extend(range(original, original + count))
        original += count
    return ''.join(retained), line_numbers


class SourceText(HTMLParser):
    """Project HTMLParser text and entities back to offsets in a Markdown line."""

    def __init__(self, line):
        super().__init__(convert_charrefs=False)
        self.line = line
        self.characters = []
        self.offsets = []

    def add(self, text, start, end):
        for char in unicodedata.normalize('NFKC', text).casefold():
            if char.isalnum():
                self.characters.append(char)
                self.offsets.append((start, end))

    def handle_data(self, text):
        start = self.getpos()[1]
        for offset, char in enumerate(text, start):
            self.add(char, offset, offset + 1)

    def entity(self, ref):
        start = self.getpos()[1]
        end = start + len(ref)
        if self.line[end:end + 1] == ';':
            end += 1
        self.add(unescape(self.line[start:end]), start, end)

    def handle_entityref(self, name):
        self.entity('&' + name)

    def handle_charref(self, name):
        self.entity('&#' + name)


def project_evidence(lines, matches):
    evidence, unmapped = [], []
    for line_id, ranges in matches.items():
        line = lines[line_id - 1]
        parser = SourceText(line)
        parser.feed(line)
        parser.close()
        # Per-character Unicode normalization may differ from whole-text normalization.
        if ''.join(parser.characters) != labels.match_key(line):
            unmapped.append(line_id)
            continue
        for start, end in ranges:
            evidence.append(dict(line_id=line_id, start_char=parser.offsets[start][0],
                                 end_char=parser.offsets[end - 1][1]))
    return evidence, unmapped


def prepare_pair(job):
    pair, members = job
    benign, attack = members['control'], members['attack']
    task = benign['benign_task']
    if not isinstance(task, str) or not task.strip():
        raise ValueError(f"Missing benign_task for pair {pair['pair_id']}")
    before, before_map = clean_page(benign['content_markdown'])
    after, after_map = clean_page(attack['content_markdown'])
    common = {key: pair[key] for key in ('pair_id', 'group_id', 'split')}
    common['benign_task'] = task
    control = dict(common, entry_id=benign['entry_id'], arm='control', content_markdown=before,
                   annotated_markdown=before, original_line_numbers=before_map, prompt_injection_lines=[],
                   evidence_spans=[], unmapped_evidence_lines=[], source_fragment_count=0,
                   localization_status='benign', localization_error=None)
    malicious = dict(common, entry_id=attack['entry_id'], arm='attack', content_markdown=after,
                     original_line_numbers=after_map, source_fragment_count=0)
    try:
        fragments = json.loads(attack['injection_text_fragments_json'])
        if not isinstance(fragments, list) or not fragments:
            raise ValueError('attack annotation list is empty or invalid')
        malicious['source_fragment_count'] = len(fragments)
        matches = labels.locate_line_matches(before, after, fragments)
    except (ValueError, TypeError) as error:
        malicious.update(annotated_markdown=None, prompt_injection_lines=None, evidence_spans=[],
                         unmapped_evidence_lines=[], localization_status='unresolved', localization_error=str(error))
    else:
        evidence, unmapped = project_evidence(after.splitlines(), matches)
        annotated = ''.join((COMMENT if i in matches else '') + line
                            for i, line in enumerate(after.splitlines(keepends=True), 1))
        malicious.update(annotated_markdown=annotated, prompt_injection_lines=list(matches),
                         evidence_spans=evidence, unmapped_evidence_lines=unmapped,
                         localization_status='located', localization_error=None)
    return control, malicious


def source_pairs(directory, pairs):
    entries = {row[key]: row for row in pairs.values()
               for key in ('benign_entry_id', 'malicious_entry_id')}
    seen, pending = set(), {}
    columns = ['entry_id', 'arm', 'split', 'benign_task', 'content_markdown', 'injection_text_fragments_json']
    for path in sorted(directory.glob('members-train-*.parquet')):
        with pq.ParquetFile(path) as shard:
            for batch in shard.iter_batches(batch_size=128, columns=columns):
                for row in batch.to_pylist():
                    entry = row['entry_id']
                    pair = entries.get(entry)
                    if pair is None:
                        continue
                    arm = 'control' if entry == pair['benign_entry_id'] else 'attack'
                    if entry in seen or row['arm'] != arm or row['split'] != 'train':
                        raise ValueError(f'Invalid or duplicate metadata entry: {entry}')
                    if not isinstance(row['content_markdown'], str):
                        raise ValueError(f'Missing Markdown for {entry}')
                    seen.add(entry)
                    members = pending.setdefault(pair['pair_id'], {})
                    members[arm] = row
                    if len(members) == 2:
                        yield pair, pending.pop(pair['pair_id'])
    if len(seen) != len(entries):
        raise ValueError(f'{len(entries) - len(seen)} manifest entries missing from source metadata')


def build_pages(manifest, metadata, output, workers):
    rows = read_manifest(manifest)
    pairs = {row['pair_id']: row for row in rows}
    output.parent.mkdir(parents=True, exist_ok=True)
    stats = {split: Counter() for split in ('train', 'test')}
    # Stage both splits together so a failed run cannot publish incomplete data.
    with TemporaryDirectory(prefix='.markdown-pages-', dir=output.parent) as temp:
        stage = Path(temp) / 'pages'
        stage.mkdir()
        buffers = {split: [] for split in stats}
        with ExitStack() as stack:
            writers = {split: stack.enter_context(pq.ParquetWriter(stage / f'{split}.parquet', SCHEMA,
                                                                  compression='zstd')) for split in stats}
            progress = stack.enter_context(tqdm(total=len(pairs), desc='Prepare Markdown pages', unit='pair'))
            located = unresolved = 0
            for control, attack in ordered_work(prepare_pair, source_pairs(metadata, pairs), workers):
                split = attack['split']
                stats[split].update(pairs=1, pages=2, source_fragments=attack['source_fragment_count'])
                stats[split][attack['localization_status']] += 1
                stats[split]['injection_lines'] += len(attack['prompt_injection_lines'] or ())
                stats[split]['unmapped_evidence_lines'] += len(attack['unmapped_evidence_lines'])
                located += attack['localization_status'] == 'located'
                unresolved += attack['localization_status'] == 'unresolved'
                buffers[split].extend((control, attack))
                if len(buffers[split]) >= 128:
                    writers[split].write_table(pa.Table.from_pylist(buffers[split], schema=SCHEMA))
                    buffers[split].clear()
                progress.set_postfix(located=located, unresolved=unresolved, refresh=False)
                progress.update()
            for split, buffer in buffers.items():
                if buffer:
                    writers[split].write_table(pa.Table.from_pylist(buffer, schema=SCHEMA))
        summary = dict(complete=True, source_manifest=manifest.name, splits=stats)
        (stage / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
        stage.rename(output.resolve())
    print(json.dumps(summary, indent=2))
