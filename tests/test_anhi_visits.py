import unittest

import main
from anhi_visits import _clean_payload


class ANHILongitudinalVisitTests(unittest.TestCase):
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
