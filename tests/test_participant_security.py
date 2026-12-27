import os
import re
import unittest
from unittest.mock import patch

import main


class ParticipantSecurityTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {
            "AUTH_SECRET": "test-auth-secret-with-at-least-thirty-two-bytes",
            "PARTICIPANT_CONTACT_ENCRYPTION_KEY": "test-contact-encryption-secret-with-at-least-thirty-two-bytes",
        })
        self.env.start()

    def tearDown(self):
        self.env.stop()

    def test_pathway_enrolment_defaults_to_no_future_follow_up_permission(self):
        payload = main.ParticipantPathwayEnrolmentRequest(
            pathway_code="stroke",
            consent_confirmed=True,
            consent_version="approved-v1",
        )
        self.assertFalse(payload.follow_up_permission)

    def test_follow_up_scheduling_requires_separate_opt_in(self):
        calls = []

        def fake_supabase(table, method="GET", payload=None, query="", prefer="return=representation"):
            calls.append((table, method))
            if table == "anhi_pathway_enrolments":
                return [{"participant_id": "participant-1", "membership_id": None, "pathway_code": "stroke"}]
            if table == "anhi_participant_consents":
                return [{"consent_decision": "granted", "follow_up_permission": False, "approved_data_use_scopes": ["stroke"]}]
            return []

        due_date = (main.datetime.now(main.timezone.utc).date() + main.timedelta(days=1)).isoformat()
        payload = main.ParticipantFollowUpScheduleRequest(
            follow_up_sequence=1,
            planned_due_date=due_date,
        )
        with patch.object(main, "_protocol_collection_status", return_value={"collection_enabled": True}):
            with patch.object(main, "_require_researcher", return_value={"sub": "researcher-1"}):
                with patch.object(main, "_supabase_rest", side_effect=fake_supabase):
                    with self.assertRaises(main.HTTPException) as error:
                        main.participant_schedule_follow_up("enrolment-1", payload, "Bearer test")
        self.assertEqual(error.exception.status_code, 403)
        self.assertNotIn(("anhi_follow_up_schedule", "POST"), calls)

    def test_email_normalization_and_validation(self):
        self.assertEqual(main._participant_normalize_email("  PERSON@Example.COM "), "person@example.com")
        with self.assertRaises(main.HTTPException) as error:
            main._participant_normalize_email("not-an-email")
        self.assertEqual(error.exception.status_code, 422)

    def test_contact_encryption_round_trip(self):
        email = "participant@example.org"
        encrypted = main._participant_encrypt_contact(email)
        self.assertTrue(encrypted.startswith("\\x"))
        self.assertNotIn(email, encrypted)
        self.assertEqual(main._participant_decrypt_contact(encrypted), email)

    def test_contact_lookup_is_stable_and_keyed(self):
        first = main._participant_contact_hmac("participant@example.org")
        second = main._participant_contact_hmac("participant@example.org")
        other = main._participant_contact_hmac("other@example.org")
        self.assertEqual(first, second)
        self.assertNotEqual(first, other)

    def test_passwords_use_argon2id_and_verify(self):
        encoded = main._participant_hash_password("A-long-test-password-2026")
        self.assertTrue(encoded.startswith("$argon2id$"))
        self.assertTrue(main._participant_verify_password("A-long-test-password-2026", encoded))
        self.assertFalse(main._participant_verify_password("incorrect-password", encoded))
        self.assertFalse(main._participant_verify_password("anything", "pbkdf2_sha256$old$hash"))

    def test_password_length_is_enforced(self):
        with self.assertRaises(main.HTTPException) as error:
            main._participant_hash_password("short")
        self.assertEqual(error.exception.status_code, 422)

    def test_activation_and_recovery_hashes_are_purpose_scoped(self):
        activation = main._participant_secret_hash("activation", "one-time-code", "participant-1")
        recovery = main._participant_secret_hash("password-reset", "one-time-code", "participant-1")
        other_person = main._participant_secret_hash("activation", "one-time-code", "participant-2")
        self.assertNotEqual(activation, recovery)
        self.assertNotEqual(activation, other_person)

    def test_generated_participant_code_has_expected_shape(self):
        code = main._participant_new_code()
        self.assertRegex(code, r"^ANH-[A-HJ-NP-Z2-9]{4}-[A-HJ-NP-Z2-9]{4}-[A-HJ-NP-Z2-9]{4}$")

    def test_profile_accepts_research_fields_but_rejects_direct_identifiers(self):
        profile = main._participant_profile_scrub({
            "age": 46,
            "education": "undergraduate",
            "nutrition": {"salt_frequency": "sometimes"},
            "stress_domains": [1, 2, 3],
        })
        self.assertEqual(profile["age"], 46)
        with self.assertRaises(main.HTTPException) as error:
            main._participant_profile_scrub({"email": "person@example.org", "age": 46})
        self.assertEqual(error.exception.status_code, 422)
        with self.assertRaises(main.HTTPException):
            main._participant_profile_scrub({"account": {"participant_id": "private-id"}})

    def test_participant_session_persists_only_jti_hash(self):
        calls = []

        def fake_supabase(table, method="POST", payload=None, query="", prefer="return=minimal"):
            calls.append((table, method, payload, query))
            return None

        participant = {"participant_id": "participant-uuid", "participant_code": "ANH-ABCD-EFGH-JKLM"}
        account = {"account_id": "account-uuid"}
        with patch.object(main, "_supabase_rest", side_effect=fake_supabase):
            result = main._participant_issue_session(account, participant)

        claims = main._read_token(result["access_token"])
        self.assertEqual(claims["role"], "participant")
        self.assertEqual(claims["participant_id"], participant["participant_id"])
        self.assertEqual(claims["account_id"], account["account_id"])
        self.assertTrue(claims.get("jti"))
        session_insert = calls[0][2][0]
        self.assertIn("token_jti_hash", session_insert)
        self.assertNotEqual(session_insert["token_jti_hash"], claims["jti"])
        self.assertEqual(result["expires_in"], 28800)

    def test_participant_authorization_uses_signed_in_account_not_browser_input(self):
        claims = {
            "role": "participant",
            "participant_id": "participant-1",
            "account_id": "account-1",
            "jti": "session-token-id",
        }
        responses = [
            [{"participant_session_id": "session-1"}],
            [{"account_id": "account-1", "participant_id": "participant-1", "account_status": "active"}],
            [{"participant_id": "participant-1", "participant_code": "ANH-AAAA-BBBB-CCCC", "registry_status": "active"}],
        ]
        queries = []

        def fake_supabase(table, method="GET", payload=None, query="", prefer="return=representation"):
            queries.append((table, query))
            return responses.pop(0)

        with patch.object(main, "_claims_from_request", return_value=claims), \
             patch.object(main, "_participant_secret_hash", return_value="hashed-jti"), \
             patch.object(main, "_supabase_rest", side_effect=fake_supabase):
            result = main._require_participant("Bearer signed-token")

        self.assertEqual(result["participant_id"], "participant-1")
        account_query = queries[1][1]
        self.assertIn("account_id=eq.account-1", account_query)
        self.assertIn("participant_id=eq.participant-1", account_query)

    def test_legacy_field_token_cannot_access_new_account_endpoints(self):
        claims = {"role": "participant", "sub": "ANH-LEGACY-ID"}
        with patch.object(main, "_claims_from_request", return_value=claims):
            with self.assertRaises(main.HTTPException) as error:
                main._require_participant("Bearer legacy-token")
        self.assertEqual(error.exception.status_code, 403)


if __name__ == "__main__":
    unittest.main()
