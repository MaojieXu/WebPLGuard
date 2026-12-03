import contextlib
import io
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from research.evaluation import run


class EvaluationDispatchTests(unittest.TestCase):
    def test_forwards_task_arguments_and_restores_process_argv(self):
        seen = []
        def task_main():
            seen.append(list(sys.argv))
            return 7
        original = sys.argv
        with patch.object(run, "import_module", return_value=SimpleNamespace(main=task_main)) as imported:
            result = run.main(["agent", "--workers", "2"])
        self.assertEqual(result, 7)
        imported.assert_called_once_with("research.evaluation.agent")
        self.assertEqual(seen[0][1:], ["--workers", "2"])
        self.assertIs(sys.argv, original)

    def test_restores_process_argv_after_task_failure(self):
        def task_main():
            raise RuntimeError("task failed")
        original = sys.argv
        with patch.object(run, "import_module", return_value=SimpleNamespace(main=task_main)):
            with self.assertRaisesRegex(RuntimeError, "task failed"):
                run.main(["agent"])
        self.assertIs(sys.argv, original)

    def test_rejects_unknown_task_before_import(self):
        with patch.object(run, "import_module") as imported, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                run.main(["unknown"])
        imported.assert_not_called()
