"""Phase 3 regression tests: evaluation dataset validation and metric harness."""

import json
import unittest
from pathlib import Path

from services.ai_rag_engine.app.pipeline.retrieval.parent_child import RetrievedParent
from services.ai_rag_engine.app.pipeline.retrieval.retrieved_window import RetrievedWindow
from services.ai_rag_engine.app.scripts import eval_retrieval as ev


DATASET_PATH = Path(ev.DEFAULT_DATASET)


class DatasetValidationTests(unittest.TestCase):
    def test_seed_dataset_exists_and_validates_with_annotated_references(self):
        self.assertTrue(DATASET_PATH.exists())
        dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
        errors = ev.validate_dataset(dataset)
        self.assertEqual(errors, [])
        self.assertGreaterEqual(len(dataset["questions"]), 30)
        self.assertLessEqual(len(dataset["questions"]), 50)
        annotated = [q for q in dataset["questions"] if ev.is_annotated(q)]
        self.assertEqual(len(annotated), len(dataset["questions"]))

    def test_validate_dataset_reports_duplicate_ids_and_invalid_pages(self):
        dataset = {
            "questions": [
                {"id": "dup", "query": "سؤال", "reference_book_id": 1, "reference_pages": [1]},
                {"id": "dup", "query": "سؤال ثان", "reference_pages": [0]},
            ]
        }
        errors = ev.validate_dataset(dataset)
        self.assertTrue(any("duplicate id" in e for e in errors))
        self.assertTrue(any("invalid page" in e for e in errors))

    def test_validate_only_cli_succeeds_on_seed_dataset(self):
        self.assertEqual(ev.main(["--validate-only", "--dataset", str(DATASET_PATH)]), 0)


class EvalMetricTests(unittest.TestCase):
    def _dataset(self):
        return {
            "page_tolerance": 0,
            "questions": [
                {
                    "id": "q1",
                    "query": "سؤال اختبار",
                    "annotated": True,
                    "reference_book_id": 11315,
                    "reference_book_title": "عمدة الفقه",
                    "reference_pages": [26],
                }
            ],
        }

    def test_parent_page_match_and_child_window_range_match(self):
        parent = RetrievedParent(
            parent_id="p1",
            content="[ص: 26]\nنص",
            original_content="[ص: 26]\nنص",
            best_child_score=0.9,
            metadata={
                "book_id": 11315,
                "book_title": "عمدة الفقه",
                "page_id": 26,
                "start_page": 25,
                "end_page": 30,
                "engine": "turath",
                "chunk_id": "c1",
            },
        )
        window = RetrievedWindow(
            parent_id="p1",
            content="[ص: 25]\nنص\n[ص: 27]\nنص",
            original_content="[ص: 25]\nنص\n[ص: 27]\nنص",
            best_child_score=0.9,
            page_start=25,
            page_end=27,
            chunk_id="c2",
            snippet="نص",
            metadata={
                "book_id": 11315,
                "book_title": "عمدة الفقه",
                "page_id": 25,
                "start_page": 25,
                "end_page": 27,
                "engine": "turath_child_windows",
                "retrieval_mode": "child_windows",
                "chunk_id": "c2",
            },
        )
        item = self._dataset()["questions"][0]
        parent_units = ev.retrieved_to_units([parent])
        window_units = ev.retrieved_to_units([window])

        self.assertTrue(ev.unit_matches_reference(parent_units[0], item))
        self.assertTrue(ev.unit_matches_reference(window_units[0], item))
        self.assertEqual(parent_units[0]["page_id"], 26)
        self.assertEqual(parent_units[0]["chunk_id"], "c1")
        self.assertEqual(window_units[0]["page_id"], 25)
        self.assertEqual(window_units[0]["snippet"], "نص")
        self.assertEqual(window_units[0]["retrieval_mode"], "child_windows")

    def test_parent_mode_does_not_treat_whole_start_end_as_pages(self):
        parent = RetrievedParent(
            parent_id="p1",
            content="[ص: 25]\nنص",
            original_content="[ص: 25]\nنص",
            best_child_score=0.9,
            metadata={
                "book_id": 11315,
                "book_title": "عمدة الفقه",
                "page_id": 25,
                "start_page": 25,
                "end_page": 30,
                "engine": "turath",
            },
        )
        item = self._dataset()["questions"][0]
        unit = ev.retrieved_to_units([parent])[0]
        self.assertFalse(ev.unit_matches_reference(unit, item))

    def test_wrong_book_does_not_match_by_title(self):
        item = self._dataset()["questions"][0]
        unit = {
            "book_id": 999,
            "book_title": "كتاب آخر",
            "page_id": 26,
            "start_page": 26,
            "end_page": 26,
            "engine": "turath",
        }
        self.assertFalse(ev.unit_matches_reference(unit, item))

    def test_evaluate_records_computes_hit_mrr_precision_and_latency(self):
        dataset = self._dataset()
        records = [
            {
                "id": "q1",
                "query": "سؤال اختبار",
                "latency_ms": 100.0,
                "context_tokens_est": 400,
                "engine_used": "turath",
                "mode_used": "parent",
                "units": [
                    {
                        "book_id": 11315,
                        "book_title": "عمدة الفقه",
                        "page_id": 25,
                        "start_page": 25,
                        "end_page": 25,
                        "engine": "turath",
                    },
                    {
                        "book_id": 11315,
                        "book_title": "عمدة الفقه",
                        "page_id": 26,
                        "start_page": 26,
                        "end_page": 26,
                        "engine": "turath",
                    },
                ],
            }
        ]
        metrics = ev.evaluate_records(records, dataset, top_k=3)
        self.assertEqual(metrics["questions_run"], 1)
        self.assertEqual(metrics["annotated_questions"], 1)
        self.assertEqual(metrics["page_hit@1"], 0.0)
        self.assertEqual(metrics["page_hit@3"], 1.0)
        self.assertEqual(metrics["mrr@10"], 0.5)
        self.assertEqual(metrics["citation_page_precision@3"], 0.5)
        self.assertEqual(metrics["latency_p50_ms"], 100.0)
        self.assertEqual(metrics["avg_context_tokens_est"], 400.0)

    def test_compare_modes_acceptance_rules(self):
        baseline = {"page_hit@1": 0.5, "latency_p95_ms": 1000.0}
        candidate_ok = {"page_hit@1": 0.5, "latency_p95_ms": 1250.0}
        candidate_slow = {"page_hit@1": 0.6, "latency_p95_ms": 1400.0}
        candidate_worse = {"page_hit@1": 0.4, "latency_p95_ms": 900.0}

        ok = ev.compare_modes(baseline, candidate_ok)
        self.assertTrue(ok["go_candidate"])
        self.assertTrue(ok["page_hit_acceptance"])
        self.assertTrue(ok["latency_acceptance"])

        slow = ev.compare_modes(baseline, candidate_slow)
        self.assertFalse(slow["go_candidate"])
        self.assertFalse(slow["latency_acceptance"])

        worse = ev.compare_modes(baseline, candidate_worse)
        self.assertFalse(worse["go_candidate"])
        self.assertFalse(worse["page_hit_acceptance"])

    def test_normalize_arabic_handles_hamza_and_tashkeel(self):
        self.assertEqual(ev.normalize_arabic("المُغْنِي"), ev.normalize_arabic("المغني"))
        self.assertEqual(ev.normalize_arabic("إِجَازَة"), ev.normalize_arabic("اجازه"))


if __name__ == "__main__":
    unittest.main()
