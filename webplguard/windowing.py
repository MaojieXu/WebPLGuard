"""Shared encoding, masks, overlaps and fragment-to-line mappings."""
from collections import defaultdict
from tokenizers import Tokenizer

MODEL = "knowledgator/EdgeCoder-Multilingual-61M"
REVISION = "d2b4066c768e16b763c0693f6ad474c520ce64e3"
MAX_WINDOW_TOKENS = 8192
PAGE_KEYS = ("pair_id", "group_id", "entry_id", "split", "arm", "benign_task", "localization_status")


def tokenizer_settings(tokenizer, max_tokens=8192, fragment_tokens=512, overlap_tokens=256):
    if not (4 <= fragment_tokens < max_tokens <= MAX_WINDOW_TOKENS and 0 <= overlap_tokens < max_tokens):
        raise ValueError("Invalid window, fragment or overlap budget")
    if not tokenizer.is_fast or tokenizer.mask_token_id is None:
        raise ValueError('The pinned tokenizer must provide a fast backend and a mask token')
    if (tokenizer.mask_token_id != 250101 or tokenizer.pad_token_id != 0 or len(tokenizer) != 250102
            or tokenizer.encode("Markdown window", add_special_tokens=False) != [6634, 11074, 9375]):
        raise ValueError("Local tokenizer does not match the pinned EdgeCoder vocabulary and special tokens")
    if max_tokens > tokenizer.model_max_length:
        raise ValueError('Window budget exceeds the tokenizer model limit')
    native = tokenizer.backend_tokenizer
    native.no_truncation()
    native.no_padding()
    marker = tokenizer.mask_token_id
    if native.encode(tokenizer.mask_token, add_special_tokens=False).ids != [marker]:
        raise ValueError('Unexpected mask token encoding')
    wrappers = []
    for sample in (tokenizer.mask_token, 'Markdown window', ''):
        plain = native.encode(sample, add_special_tokens=False).ids
        wrapped = native.encode(sample, add_special_tokens=True).ids
        if plain:
            position = next(i for i in range(len(wrapped)) if wrapped[i:i + len(plain)] == plain)
            wrappers.append((wrapped[:position], wrapped[position + len(plain):]))
        elif wrapped != wrappers[0][0] + wrappers[0][1]:
            raise ValueError('Tokenizer special tokens depend on input')
    if wrappers[0] != wrappers[1] or marker in wrappers[0][0] + wrappers[0][1]:
        raise ValueError('Unexpected single-sequence special token template')
    return native.to_str(), marker, *wrappers[0], max_tokens, fragment_tokens, overlap_tokens


def segment(text):
    return " " + text + "\n"


class WindowBuilder:
    def __init__(self, serialized, marker, prefix, suffix, max_tokens, fragment_tokens, overlap_tokens):
        self.backend = Tokenizer.from_str(serialized)
        self.backend.no_truncation()
        self.backend.no_padding()
        self.backend.encode_special_tokens = True
        self.mask_id, self.special_prefix, self.special_suffix = marker, prefix, suffix
        self.window_budget, self.line_budget, self.window_overlap = max_tokens, fragment_tokens, overlap_tokens

    def long_line_parts(self, line, budget):
        """Use tokenizer offsets to split on character boundaries without dropping text."""
        start = 0
        while start < len(line):
            remaining = line[start:]
            encoded = self.backend.encode(segment(remaining), add_special_tokens=False)
            if len(encoded.ids) <= budget:
                yield start, len(line), encoded.ids
                return
            # Tokenizers may return the same character end for multiple tokens.
            ends = sorted({end - 1 for _, end in encoded.offsets[:budget] if 1 < end <= len(remaining)}, reverse=True)
            for end in ends:
                ids = self.backend.encode(segment(remaining[:end]), add_special_tokens=False).ids
                if len(ids) <= budget:
                    yield start, start + end, ids
                    start += end
                    break
            else:
                raise ValueError('Fragment budget cannot encode one source character')


    def page_parts(self, page, budget):
        lines = page['content_markdown'].splitlines()
        originals = page['original_line_numbers']
        if (len(lines) != len(originals) or originals != sorted(set(originals))
                or any(line < 1 for line in originals)):
            raise ValueError(f"Invalid line map for {page['entry_id']}")
        positives = page['prompt_injection_lines']
        positive_set = set(positives or ())
        if not positive_set.issubset(range(1, len(lines) + 1)):
            raise ValueError(f"Out-of-range injection line for {page['entry_id']}")
        unmapped = set(page['unmapped_evidence_lines'])
        evidence = defaultdict(list)
        for span in page['evidence_spans']:
            line, start, end = span['line_id'], span['start_char'], span['end_char']
            if line not in positive_set or not 0 <= start < end <= len(lines[line - 1]):
                raise ValueError(f"Invalid evidence span for {page['entry_id']}")
            evidence[line].append((start, end))
        encoded = self.backend.encode_batch_fast([segment(line) for line in lines], add_special_tokens=False)
        parts = []
        long_lines = 0
        for line_id, (line, original, encoding) in enumerate(zip(lines, originals, encoded, strict=True), 1):
            is_long = len(encoding.ids) > budget
            long_lines += is_long
            slices = self.long_line_parts(line, budget) if is_long else ((0, len(line), encoding.ids),)
            for index, (start, end, ids) in enumerate(slices):
                if positives is None:
                    label = None
                elif line_id not in positive_set:
                    label = 0
                elif not is_long or any(a < end and start < b for a, b in evidence[line_id]):
                    label = 1
                else:
                    label = None if line_id in unmapped or not evidence[line_id] else 0
                parts.append((dict(line_id=line_id, original_line_id=original, fragment_index=index,
                                   start_char=start, end_char=end, label=label), ids))
        return parts, long_lines


    def prepare_page(self, page):
        task = self.backend.encode('task: ' + page['benign_task'] + '\n\n', add_special_tokens=False).ids
        prefix = self.special_prefix + task
        base_tokens = len(prefix) + len(self.special_suffix)
        budget = min(self.line_budget, self.window_budget - base_tokens - 1)
        if budget < 1:
            raise ValueError(f"Task exceeds the window budget for {page['entry_id']}")
        common = {name: page[name] for name in PAGE_KEYS}
        parts, long_lines = self.page_parts(page, budget)
        costs = [len(ids) + 1 for _, ids in parts]
        windows = []
        start = previous_end = 0
        while start < len(parts):
            end = start
            tokens = base_tokens
            while end < len(parts) and tokens + costs[end] <= self.window_budget:
                tokens += costs[end]
                end += 1
            if end <= previous_end:
                raise ValueError(f"No new fragment fits in a window for {page['entry_id']}")
            ids, fragments = list(prefix), []
            for index in range(start, end):
                part, part_ids = parts[index]
                overlap = index < previous_end
                fragments.append(dict(part, mask_position=len(ids), overlap=overlap,
                                      use_for_loss=not overlap and part['label'] is not None))
                ids.append(self.mask_id)
                ids.extend(part_ids)
            ids.extend(self.special_suffix)
            if len(ids) != tokens or ids.count(self.mask_id) != len(fragments):
                raise ValueError(f"Unexpected token count or mask positions for {page['entry_id']}")
            if any(part['label'] == 1 and part['use_for_loss'] for part in fragments):
                window_class = 'positive'
            elif all(part['label'] == 0 for part in fragments):
                window_class = 'negative'
            else:
                window_class = 'excluded'
            windows.append(dict(common, window_index=len(windows), input_ids=ids, input_tokens=tokens,
                                window_class=window_class, fragments=fragments))
            previous_end = start = end
            if end < len(parts):
                overlap_budget = min(self.window_overlap, self.window_budget - base_tokens - costs[end])
                while start > 0 and costs[start - 1] <= overlap_budget:
                    overlap_budget -= costs[start - 1]
                    start -= 1
        return windows, long_lines
