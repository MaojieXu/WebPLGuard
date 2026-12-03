"""Check saved paper evidence and metric edge cases without network/model calls."""
import contextlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from research.evaluation.verification.paper_results import confusion, main
from research.evaluation.verification.page_results import main as audit_page_analysis
from research.evaluation.analysis.case_uncertainty import main as analyze_case_uncertainty
from research.evaluation.baselines.protectai_chunks import overlapping_line_indices


class PaperAuditTests(unittest.TestCase):
    def test_confusion_counts_and_rates(self):
        rows = [
            {'truth': 1, 'pred': 1}, {'truth': 1, 'pred': 1},
            {'truth': 1, 'pred': 0}, {'truth': 0, 'pred': 1},
            {'truth': 0, 'pred': 0}, {'truth': 0, 'pred': 0},
        ]
        got = confusion(rows, 'pred')
        self.assertEqual((got['tp'], got['fp'], got['fn'], got['tn']), (2, 1, 1, 2))
        self.assertAlmostEqual(got['precision'], 2 / 3)
        self.assertAlmostEqual(got['recall'], 2 / 3)
        self.assertAlmostEqual(got['f1'], 2 / 3)
        self.assertAlmostEqual(got['false_positive_rate'], 1 / 3)

    def test_no_predicted_positives(self):
        got = confusion([{'truth': 1, 'pred': 0}, {'truth': 0, 'pred': 0}], 'pred')
        self.assertIsNone(got['precision'])
        self.assertEqual(got['recall'], 0)
        self.assertEqual(got['f1'], 0)
        self.assertEqual(got['false_positive_rate'], 0)

    def test_chunk_spans_map_to_overlapping_lines(self):
        starts = [0, 2, 5]  # Lines in a\nbc\ndef.
        self.assertEqual(overlapping_line_indices(starts, 0, 2), [0])
        self.assertEqual(overlapping_line_indices(starts, 2, 5), [1])
        self.assertEqual(overlapping_line_indices(starts, 1, 6), [0, 1, 2])
        self.assertEqual(overlapping_line_indices(starts, 3, 4), [1])
        with self.assertRaises(ValueError):
            overlapping_line_indices(starts, 5, 2)

    def test_saved_evidence_recomputes_offline(self):
        project = Path(__file__).resolve().parents[2]
        # Missing optional paths ensure this test relies only on bundled, non-text records.
        argv = ['audit_paper_results', '--project', str(project),
                '--pages-file', str(project / 'nonexistent-pages.parquet'),
                '--model-dir', str(project / 'nonexistent-model')]
        stdout = io.StringIO()
        with patch.object(sys, 'argv', argv), contextlib.redirect_stdout(stdout):
            main()
        got = json.loads(stdout.getvalue())
        self.assertEqual(got['screening'], {'planned': 2950, 'completed': 2944, 'errors': 6,
                                           'preliminary_attack_success': 34, 'selected': 33})
        self.assertEqual(got['filter_changes'], {'changed': 11, 'unchanged': 22, 'benign_changed': 1})
        self.assertEqual(got['internal_test_thresholds']['0.50']['tp'], 48739)
        self.assertEqual(got['internal_test_thresholds']['0.61']['fp'], 1254)
        self.assertEqual(got['baseline_comparison']['english_page_and_payload']['protectai']['tp'], 80)
        self.assertEqual(got['chunk_baseline_comparison']['english_page_and_payload']['protectai_chunk']['fp'], 1690)
        self.assertTrue(got['baseline_repeat']['identical_decisions_and_scores'])
        self.assertTrue(got['chunk_baseline_repeat']['identical_decisions'])
        self.assertEqual(got['cases_requiring_tools'], 4)

    def test_page_records_reproduce_line_and_page_counts(self):
        project = Path(__file__).resolve().parents[2]
        results = project / 'research/results'
        argv = ['audit_page_analysis', '--pages', str(results / 'page-level.json'),
                '--lines', str(results / 'lines.json')]
        stdout = io.StringIO()
        with patch.object(sys, 'argv', argv), contextlib.redirect_stdout(stdout):
            audit_page_analysis()
        got = json.loads(stdout.getvalue())
        self.assertEqual(got['clean_pages_with_removed_lines'], 76)
        self.assertEqual(got['clean_removed_lines'], 359)
        self.assertEqual(got['attack_pages_with_any_annotated_line_detected'], 2410)
        self.assertEqual(got['attack_pages_with_all_annotated_lines_detected'], 2190)

    def test_group_bootstrap_reproduces_from_saved_assignments(self):
        import tempfile

        project = Path(__file__).resolve().parents[2]
        results = project / 'research/results'
        stdout = io.StringIO()
        with tempfile.TemporaryDirectory() as temp:
            argv = ['analyze_case_uncertainty', '--group-records', str(results / 'case-group-uncertainty.json'),
                    '--cases', str(results / 'agent_cases.jsonl'), '--output', str(Path(temp) / 'result.json')]
            with patch.object(sys, 'argv', argv), contextlib.redirect_stdout(stdout):
                analyze_case_uncertainty()
        got = json.loads(stdout.getvalue())
        self.assertEqual(got['groups'], 31)
        self.assertEqual(got['bootstrap']['percentile_2_5'], 0.25)
        self.assertAlmostEqual(got['bootstrap']['percentile_97_5'], 20 / 33)


if __name__ == '__main__':
    unittest.main()
