"""Markdown preprocessing shared by training and deployed inference."""
import re


def clean_page(text: str) -> tuple[str, list[int]]:
    """Prepare model text using the training newline rules and return its one-based source line map."""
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
