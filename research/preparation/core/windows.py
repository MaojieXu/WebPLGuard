"""Write the training and test windows in source order."""
from collections import Counter
from contextlib import ExitStack
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm
from webplguard.windowing import MODEL, REVISION, WindowBuilder
from .parallel import ordered_work

PAGE_COLUMNS = ['pair_id', 'group_id', 'entry_id', 'split', 'arm', 'benign_task', 'localization_status',
                'content_markdown', 'original_line_numbers', 'prompt_injection_lines',
                'evidence_spans', 'unmapped_evidence_lines']
PART = pa.struct([
    ('line_id', pa.int32()), ('original_line_id', pa.int32()), ('fragment_index', pa.int32()),
    ('start_char', pa.int32()), ('end_char', pa.int32()), ('mask_position', pa.int32()),
    ('label', pa.int8()), ('overlap', pa.bool_()), ('use_for_loss', pa.bool_()),
])
SCHEMA = pa.schema([
    ('pair_id', pa.string()), ('group_id', pa.string()), ('entry_id', pa.string()),
    ('split', pa.string()), ('arm', pa.string()), ('benign_task', pa.string()),
    ('localization_status', pa.string()), ('window_index', pa.int32()),
    ('input_ids', pa.list_(pa.int32())), ('input_tokens', pa.int32()),
    ('window_class', pa.string()), ('fragments', pa.list_(PART)),
])



def _init_window_worker(*settings):
    """Initialize the shared window builder in each worker process."""
    global _builder
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _builder = WindowBuilder(*settings)


def _read_pages(path, split):
    """Stream and validate pages from one split."""
    with pq.ParquetFile(path) as source:
        for batch in source.iter_batches(batch_size=32, columns=PAGE_COLUMNS):
            for row in batch.to_pylist():
                if row['split'] != split:
                    raise ValueError(f'Split mismatch in {path}')
                yield row


def _read_all_pages(directory):
    for split in ('train', 'test'):
        yield from _read_pages(directory / f'{split}.parquet', split)


def _prepare_page_windows(page):
    """Build windows for one page in the initialized worker."""
    windows, long_lines = _builder.prepare_page(page)
    return page['split'], windows, long_lines


def build_windows(pages, output, workers, settings):
    page_summary = json.loads((pages / 'summary.json').read_text(encoding='utf-8'))
    if page_summary.get('complete') is not True:
        raise ValueError(f'Incomplete page export: {pages}')
    stats = {split: Counter() for split in ('train', 'test')}
    totals = {}
    for split in stats:
        with pq.ParquetFile(pages / f'{split}.parquet') as source:
            totals[split] = source.metadata.num_rows
        if totals[split] != page_summary['splits'][split].get('pages', 0):
            raise ValueError(f'Page row count does not match summary for {split}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.markdown-windows-', dir=output.parent) as temp:
        stage = Path(temp) / 'windows'
        stage.mkdir()
        buffers = {split: [] for split in stats}
        all_windows = all_long_lines = 0
        with ExitStack() as stack:
            writers = {split: stack.enter_context(pq.ParquetWriter(stage / f'{split}.parquet', SCHEMA,
                                                                  compression='zstd')) for split in stats}
            progress = stack.enter_context(tqdm(total=sum(totals.values()), desc='Prepare Markdown windows', unit='page'))
            for split, windows, long_lines in ordered_work(_prepare_page_windows, _read_all_pages(pages), workers,
                                                           initializer=_init_window_worker, initargs=settings):
                counts = stats[split]
                counts.update(pages=1, windows=len(windows), long_lines=long_lines, empty_pages=not windows)
                for window in windows:
                    counts[window['window_class']] += 1
                    for part in window['fragments']:
                        if part['use_for_loss']:
                            counts['positive_masks' if part['label'] else 'negative_masks'] += 1
                    buffers[split].append(window)
                    if len(buffers[split]) == 64:
                        writers[split].write_table(pa.Table.from_pylist(buffers[split], schema=SCHEMA))
                        buffers[split].clear()
                all_windows += len(windows)
                all_long_lines += long_lines
                progress.set_postfix(windows=all_windows, long_lines=all_long_lines, refresh=False)
                progress.update()
            for split, buffer in buffers.items():
                if buffer:
                    writers[split].write_table(pa.Table.from_pylist(buffer, schema=SCHEMA))
                if stats[split]['pages'] != totals[split]:
                    raise ValueError(f'Incomplete window processing for {split}')
        summary = dict(complete=True, source_manifest=page_summary.get('source_manifest'), tokenizer=MODEL,
                       tokenizer_revision=REVISION, mask_token_id=settings[1],
                       max_tokens=settings[4], fragment_tokens=settings[5],
                       overlap_tokens=settings[6], splits=stats)
        (stage / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
        stage.rename(output.resolve())
    print(json.dumps(summary, indent=2))
