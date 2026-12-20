from __future__ import annotations

import unittest

from pydantic import ValidationError

from server.app import GradeIn, ScheduleIn
from server.contracts import ErrorSpan, Event


class ContractTests(unittest.TestCase):
    def test_zero_based_product_item_ids_are_valid(self):
        body = GradeIn(item_id=0, user_id="u_test")
        self.assertEqual(body.item_id, 0)

    def test_grade_requires_item_id(self):
        with self.assertRaises(ValidationError):
            GradeIn(user_id="u_test")

    def test_grade_rejects_unknown_item_type(self):
        with self.assertRaises(ValidationError):
            GradeIn(item_id=2, item_type="essay", user_id="u_test")

    def test_grade_rejects_unbounded_user_id(self):
        with self.assertRaises(ValidationError):
            GradeIn(item_id=2, user_id="x" * 65)

    def test_schedule_rejects_duplicate_or_negative_ids(self):
        with self.assertRaises(ValidationError):
            ScheduleIn(candidate_ids=[1, 1], user_id="u_test")
        with self.assertRaises(ValidationError):
            ScheduleIn(candidate_ids=[-1], user_id="u_test")

    def test_schedule_bounds_candidate_count(self):
        with self.assertRaises(ValidationError):
            ScheduleIn(candidate_ids=list(range(501)), user_id="u_test")

    def test_error_span_rejects_inverted_range(self):
        with self.assertRaises(ValidationError):
            ErrorSpan(start=5, end=2, text="x")

    def test_review_pass_does_not_feed_fsrs(self):
        event = Event(item_id=0, event_type="review_pass", source_agent="critic")
        self.assertFalse(event.feeds_fsrs)

    def test_event_payload_is_bounded(self):
        with self.assertRaises(ValidationError):
            Event(item_id=0, event_type="grade", source_agent="frontend",
                  payload={"text": "x" * (17 * 1024)})

    def test_event_payload_rejects_raw_text_fields_and_nested_values(self):
        with self.assertRaisesRegex(ValidationError, "unsupported event payload fields"):
            Event(item_id=0, event_type="grade", source_agent="frontend",
                  payload={"g": 2, "t": 1730000000000, "answer": "private sentence"})
        with self.assertRaisesRegex(ValidationError, "nested data"):
            Event(item_id=0, event_type="grade", source_agent="test",
                  payload={"metadata": {"answer_fp": "0123456789abcdef"}})

    def test_evidence_events_accept_only_fingerprint_identifiers(self):
        grade = Event(
            item_id=0, event_type="grade", source_agent="grader",
            payload={"score": 0.0, "answer_fp": "0123456789abcdef",
                     "user_fp": "fedcba9876543210"},
        )
        chinglish = Event(
            item_id=0, event_type="chinglish", source_agent="explainer",
            payload={"category": "V", "sentence_fp": "0123456789abcdef"},
        )
        self.assertEqual(grade.payload["answer_fp"], "0123456789abcdef")
        self.assertEqual(chinglish.payload["category"], "V")
        with self.assertRaisesRegex(ValidationError, "fingerprint"):
            Event(item_id=0, event_type="chinglish", source_agent="explainer",
                  payload={"category": "V", "sentence_fp": "original sentence"})

    def test_event_key_accepts_frontend_device_key(self):
        event = Event(item_id=0, event_type="grade", source_agent="frontend",
                      payload={"g": 2, "t": 1730000000000},
                      event_key="u_test:0:1730000000000")
        self.assertEqual(event.event_key, "u_test:0:1730000000000")

    def test_frontend_grade_preserves_all_four_levels(self):
        for grade in range(4):
            event = Event(
                item_id=0,
                event_type="grade",
                source_agent="frontend",
                payload={"g": grade, "t": 1730000000000},
            )
            self.assertEqual(event.grade, grade)

    def test_frontend_grade_requires_valid_level(self):
        with self.assertRaises(ValidationError):
            Event(item_id=0, event_type="grade", source_agent="frontend", payload={"g": 4})


    def test_frontend_category_seed_must_be_finite_and_bounded(self):
        for seed in (float("nan"), float("inf"), True, -5.01, 5.01, "0.5"):
            with self.subTest(seed=seed), self.assertRaises(ValidationError):
                Event(
                    item_id=0, event_type="grade", source_agent="frontend",
                    payload={"g": 2, "cat_seed": seed},
                )

    def test_cost_event_accepts_bounded_numeric_values(self):
        event = Event(item_id=0, event_type="cost", source_agent="meter",
                      payload={"tokens": 1200, "usd": 0.015})
        self.assertEqual(event.payload["tokens"], 1200)

    def test_cost_event_rejects_negative_or_non_integer_tokens(self):
        for tokens in (-1, 1.5, True, 100_000_001):
            with self.subTest(tokens=tokens), self.assertRaises(ValidationError):
                Event(item_id=0, event_type="cost", source_agent="meter",
                      payload={"tokens": tokens, "usd": 0.01})

    def test_cost_event_rejects_non_finite_or_negative_usd(self):
        for usd in (-0.01, float("nan"), float("inf"), True, 1_000_001):
            with self.subTest(usd=usd), self.assertRaises(ValidationError):
                Event(item_id=0, event_type="cost", source_agent="meter",
                      payload={"tokens": 10, "usd": usd})


if __name__ == "__main__":
    unittest.main()
