"""Map source annotation evidence to changed Markdown lines."""
from bisect import bisect_right
from difflib import SequenceMatcher
from html.parser import HTMLParser
from typing import NamedTuple
import unicodedata


class HTMLText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


def normalize_match_text(text):
    """Normalize visible text for matching annotated fragments to Markdown."""
    parser = HTMLText()
    parser.feed(text)
    parser.close()
    visible = unicodedata.normalize('NFKC', ''.join(parser.parts)).casefold()
    return ''.join(char for char in visible if char.isalnum())


class Match(NamedTuple):
    start: int
    end: int
    first_line: int
    last_line: int


def _find_fragment_matches(haystack, offsets, needle, changed):
    start = haystack.find(needle)
    while start != -1:
        first = bisect_right(offsets, start)
        last = bisect_right(offsets, start + len(needle) - 1)
        if all(line in changed for line in range(first, last + 1) if offsets[line - 1] != offsets[line]):
            yield Match(start, start + len(needle), first, last)
        start = haystack.find(needle, start + 1)


def _select_ordered_matches(candidates):
    # Forward and backward bounds keep matches that participate in a complete
    # source-order alignment. Several annotations may share a Markdown line.
    forward = []
    earliest = 0
    for index, matches in enumerate(candidates, 1):
        eligible = [match for match in matches if match.start >= earliest]
        if not eligible:
            raise ValueError(f'HTML fragment {index} has no match in annotation order')
        earliest = eligible[0].start
        forward.append(eligible)

    latest = float('inf')
    for matches in reversed(forward):
        eligible = [match for match in matches if match.start <= latest]
        latest = eligible[-1].start
        yield from eligible


def _changed_lines(before, after):
    """Find one-based lines inserted or replaced in the injected page."""
    return {
        line for op, _, _, start, end in SequenceMatcher(None, before, after, autojunk=False).get_opcodes()
        if op in ('insert', 'replace') for line in range(start + 1, end + 1)
    }


def locate_line_matches(benign, malicious, fragments):
    """Return matched ranges within each 1-based line's normalized text."""
    if not isinstance(fragments, list) or any(not isinstance(fragment, str) for fragment in fragments):
        raise ValueError('injection_text_fragments_json must encode a list of strings')
    before = benign.splitlines()
    after = malicious.splitlines()
    changed = _changed_lines(before, after)
    keys = [normalize_match_text(line) for line in after]
    offsets = [0]
    for key in keys:
        offsets.append(offsets[-1] + len(key))
    haystack = ''.join(keys)

    candidates = []
    unmatched = []
    for index, fragment in enumerate(fragments, 1):
        needle = normalize_match_text(fragment)
        matches = list(_find_fragment_matches(haystack, offsets, needle, changed)) if needle else []
        candidates.append(matches)
        if not matches:
            unmatched.append(index)
    if unmatched:
        raise ValueError(f'HTML fragments with no text match in changed lines: {unmatched}')

    by_line = {}
    for match in _select_ordered_matches(candidates):
        for line in range(match.first_line, match.last_line + 1):
            # A match's end is needed for the precise boundary within its last line.
            if keys[line - 1]:
                start = max(0, match.start - offsets[line - 1])
                end = min(len(keys[line - 1]), match.end - offsets[line - 1])
                by_line.setdefault(line, set()).add((start, end))
    return {line: sorted(ranges) for line, ranges in sorted(by_line.items())}
