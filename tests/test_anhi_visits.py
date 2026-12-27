import inspect
import unittest

import main
from anhi_visits import _clean_payload, _classify_pathway_assessment, _consent_allows_assessment, register_anhi_visit_routes


class ANHILongitudinalVisitTests(unittest.TestCase):
    def test_baseline_requires_granted_consent_but_not_future_follow_up_opt_in(self):
        consent = [{"consent_decision": "granted", "approved_data_use_scopes": ["stroke"], "follow_up_permission": False}]
        self.assertTrue(_consent_allows_assessment(consent, "stroke", requires_follow_up=False))
        self.assertFalse(_consent_allows_assessment(consent, "stroke", requires_follow_up=True))
        self.assertFalse(_consent_allows_assessment(consent, "cognitive", requires_follow_up=False))

    def test_declined_or_withdrawn_consent_blocks_assessment(self):
        for decision in ("refused", "withdrawn", "not_applicable"):
            with self.subTest(decision=decision):
                consent = [{"consent_decision": decision, "approved_data_use_scopes": ["stroke"], "follow_up_permission": True}]
                self.assertFalse(_consent_allows_assessment(consent, "stroke", requires_follow_up=False))

    def test_first_pathway_visit_is_baseline(self):
        self.assertEqual(_classify_pathway_assessment([]), "baseline")

    def test_completed_pathway_visit_makes_next_visit_follow_up(self):
        self.assertEqual(
            _classify_pathway_assessment([{"pathway_completion_status": "submitted"}]),
            "follow_up",
        )
        self.assertEqual(
            _classify_pathway_assessment([{"pathway_completion_status": "locked"}]),
            "follow_up",
        )

    def test_latest_unfinished_visit_blocks_new_submission(self):
        history = [
            {"pathway_completion_status": "in_progress"},
            {"pathway_completion_status": "submitted"},
        ]
        with self.assertRaises(main.HTTPException) as error:
            _classify_pathway_assessment(history)
        self.assertEqual(error.exception.status_code, 409)

    def test_audit_is_written_before_completion_states(self):
        source = inspect.getsource(register_anhi_visit_routes)
        audit_position = source.index('"anhi_audit_events"')
        pathway_position = source.index('"pathway_completion_status": "submitted"')
        visit_position = source.index('"visit_completion_status": "submitted"')
        self.assertLess(audit_position, pathway_position)
        self.assertLess(pathway_position, visit_position)

    def test_unfinished_pathway_visit_blocks_new_visit(self):
        for status in ("planned", "in_progress", "not_completed"):
            with self.subTest(status=status):
                with self.assertRaises(main.HTTPException) as error:
                    _classify_pathway_assessment([{"pathway_completion_status": status}])
                self.assertEqual(error.exception.status_code, 409)

    def test_visit_routes_are_registered(self):
        paths = {route.path for route in main.app.routes}
        self.assertIn("/participants/visits", paths)
        self.assertIn("/participants/visits/history", paths)
        self.assertIn("/research/participants/{participant_id}/visits", paths)
        self.assertIn("/research/follow-ups/{follow_up_id}/status", paths)

    def test_assessment_payload_removes_direct_identifiers_recursively(self):
        cleaned = _clean_payload({
            "age": 46,
            "nutrition": {"salt_frequency": "daily"},
            "contact": {"email": "person@example.org", "phone_number": "08000000000"},
            "participant_id": "private-id",
            "cognitive": [{"instrument_code": "MMSE", "total_score": 26}],
        })
        self.assertEqual(cleaned["age"], 46)
        self.assertEqual(cleaned["nutrition"]["salt_frequency"], "daily")
        self.assertNotIn("contact", cleaned)
        self.assertNotIn("participant_id", cleaned)
        self.assertEqual(cleaned["cognitive"][0]["total_score"], 26)

    def test_non_finite_values_are_removed(self):
        cleaned = _clean_payload({"risk_score": float("nan"), "valid_score": 0.75})
        self.assertNotIn("risk_score", cleaned)
        self.assertEqual(cleaned["valid_score"], 0.75)


if __name__ == "__main__":
    unittest.main()
