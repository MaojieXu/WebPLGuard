"""Ensure the public acceptance command rejects loss of benign content."""
import sys
import unittest
from unittest.mock import patch

from verify_demo import main


class DemoAcceptanceTests(unittest.TestCase):
    def test_public_clean_page_cannot_be_deleted(self):
        class DeleteAll:
            def filter(self, task, markdown):
                return {"cleaned_markdown": "", "window_count": 1,
                        "removed_lines": list(range(1, len(markdown.splitlines()) + 1))}

        with patch.object(sys, "argv", ["verify_demo.py"]), \
                patch("webplguard.MarkdownFilter", return_value=DeleteAll()):
            with self.assertRaisesRegex(AssertionError, "Unexpected line decisions"):
                main()
