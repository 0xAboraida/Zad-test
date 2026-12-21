import json
import unittest

from services.ai_rag_engine.app.pipeline.generation.citation_contract import (
    PrivateCitationStreamFilter,
    StructuredCitationResponse,
    build_structured_citation_response,
)


class StructuredCitationContractTests(unittest.TestCase):
    def setUp(self):
        self.sources = {
            "cit_1": {
                "book_id": 42,
                "book_title": "كتاب الفقه",
                "hierarchy": "كتاب الصلاة > باب المسافر",
                "chunk_id": "child_2",
                "citation_pages": [3, 4, 6],
                "start_page": 3,
                "end_page": 6,
                "source_url": "https://zad.example/library?book=42&page=3",
            },
            "cit_2": {
                "book_id": 42,
                "book_title": "كتاب الفقه",
                "hierarchy": "كتاب الصلاة > باب المسافر",
                "chunk_id": "child_4",
                "citation_pages": [9],
                "start_page": 9,
                "end_page": 9,
                "source_url": "https://zad.example/library?book=42&page=9",
            },
        }

    def test_paragraph_can_cite_multiple_chunks_and_pages_as_json(self):
        result = build_structured_citation_response(
            "الفقرة الأولى.\n[[cite:1@3,6;2@9]]\n\nفقرة بلا مصدر.",
            self.sources,
        )

        self.assertEqual(len(result.paragraphs), 2)
        self.assertEqual(result.paragraphs[0].text, "الفقرة الأولى.")
        self.assertEqual(len(result.paragraphs[0].citation_ids), 3)
        self.assertEqual(result.paragraphs[1].citation_ids, [])
        self.assertEqual(
            [item["page_id"] for item in result.citations.values()],
            [3, 6, 9],
        )
        self.assertEqual(result.citations["cit_2"]["chunk_id"], "child_2")
        self.assertTrue(result.citations["cit_2"]["source_url"].endswith("page=6"))
        self.assertNotIn("[[cite:", result.answer)

        json_payload = json.loads(result.model_dump_json())
        validated = StructuredCitationResponse.model_validate(json_payload)
        self.assertEqual(validated.paragraphs[0].citation_ids, result.paragraphs[0].citation_ids)

    def test_invalid_source_and_page_are_dropped_without_attaching_all_sources(self):
        result = build_structured_citation_response(
            "فقرة غير موثقة.\n[[cite:9@3;1@999]]",
            self.sources,
        )

        self.assertEqual(result.citations, {})
        self.assertEqual(result.paragraphs[0].citation_ids, [])
        self.assertEqual(result.answer, "فقرة غير موثقة.")

    def test_repeated_page_reference_is_deduplicated_within_paragraph(self):
        result = build_structured_citation_response(
            "فقرة.\n[[cite:1@3,3,6;1@6]]",
            self.sources,
        )

        self.assertEqual(len(result.citations), 2)
        self.assertEqual(result.paragraphs[0].citation_ids, ["cit_1", "cit_2"])

    def test_same_page_can_be_attached_to_different_paragraphs(self):
        result = build_structured_citation_response(
            "فقرة أولى.\n[[cite:1@3]]\n\nفقرة ثانية.\n[[cite:1@3]]",
            self.sources,
        )

        self.assertEqual(len(result.citations), 2)
        self.assertEqual(result.paragraphs[0].citation_ids, ["cit_1"])
        self.assertEqual(result.paragraphs[1].citation_ids, ["cit_2"])
        self.assertEqual(result.citations["cit_2"]["paragraph_index"], 1)

    def test_stream_filter_hides_markers_split_across_chunks(self):
        marker_filter = PrivateCitationStreamFilter()

        visible = "".join(
            marker_filter.push(chunk)
            for chunk in ("فقرة أولى.\n[[ci", "te:1@3]]\n", "\nفقرة ثانية.")
        )
        visible += marker_filter.finish()

        self.assertIn("فقرة أولى.", visible)
        self.assertIn("فقرة ثانية.", visible)
        self.assertNotIn("[[cite:", visible)

    def test_glued_and_unspaced_markdown_headings_are_normalized(self):
        result = build_structured_citation_response(
            "وهو من بلغ سب###1. شروط الصلاة\n[[cite:1@3]]\n\n####أ. تفصيل الشروط\nالنص.",
            self.sources,
        )

        self.assertEqual(result.paragraphs[0].text, "وهو من بلغ سب")
        self.assertEqual(result.paragraphs[0].citation_ids, [])
        self.assertEqual(result.paragraphs[1].text, "### 1. شروط الصلاة")
        self.assertEqual(result.paragraphs[1].citation_ids, ["cit_1"])
        self.assertEqual(result.paragraphs[2].text, "#### أ. تفصيل الشروط\nالنص.")
        self.assertIn("سب\n\n### 1. شروط الصلاة", result.answer)


if __name__ == "__main__":
    unittest.main()
