"""ANHI longitudinal visit API.

Adds visit-level capture on top of the protected participant registry. A single
physical encounter can contain Stroke, Cognitive, or both pathway assessments.
All persistence uses the backend service-role helper supplied by main.py.
"""
from datetime import date, datetime, timezone
from typing import Optional
from uuid import UUID
import json
import math
import re
from urllib.parse import urlencode

from fastapi import Header, HTTPException
from pydantic import BaseModel, Field


class ANHIVisitCreate(BaseModel):
    visit_date: date
    pathways: list[str] = Field(min_length=1, max_length=2)
    assessments: dict = Field(default_factory=dict)
    site_id: Optional[str] = None
    assessor_code: Optional[str] = None
    age_at_visit_years: Optional[int] = None
    age_precision: Optional[str] = None
    source_record_reference: Optional[str] = None


class ANHIFollowUpStatusUpdate(BaseModel):
    status: str
    reason_code: Optional[str] = None


IDENTITY_KEYS = {
    "name", "fullname", "firstname", "lastname", "patientname",
    "participantname", "email", "emailaddress", "phone", "phonenumber",
    "mobile", "address", "street", "hospitalnumber", "nationalid",
    "passportnumber", "dateofbirth", "birthdate", "dob", "nextofkin",
    "contactdetails", "participantcode", "participantid", "userid",
    "password", "token", "activationcode", "recoverycode"
}


def _clean_payload(value, depth=0):
    if depth > 8:
        return None
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            normalized = re.sub(r"[^a-z0-9]", "", str(key).lower())
            if normalized in IDENTITY_KEYS or item is None:
                continue
            cleaned = _clean_payload(item, depth + 1)
            if cleaned is not None:
                result[str(key)[:100]] = cleaned
        return result or None
    if isinstance(value, (list, tuple)):
        cleaned_list = [_clean_payload(item, depth + 1) for item in value[:500]]
        cleaned_list = [item for item in cleaned_list if item is not None]
        return cleaned_list or None
    if isinstance(value, str):
        return value[:2000]
    if isinstance(value, bool) or isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return None


def _classify_pathway_assessment(history):
    """Classify a new pathway encounter without promoting an unfinished baseline."""
    if not history:
        return "baseline"
    latest = history[0]
    status = latest.get("pathway_completion_status")
    if status in {"submitted", "locked"}:
        return "follow_up"
    raise HTTPException(
        status_code=409,
        detail="An earlier pathway visit is unfinished. An authorised researcher must review or close it before another visit can be submitted.",
    )


def _consent_allows_assessment(consent_rows, pathway, requires_follow_up=False):
    """Require consent for this pathway; repeat visits also require follow-up opt-in."""
    if not consent_rows or consent_rows[0].get("consent_decision") != "granted":
        return False
    approved_scopes = consent_rows[0].get("approved_data_use_scopes") or []
    if pathway not in approved_scopes:
        return False
    return not requires_follow_up or bool(consent_rows[0].get("follow_up_permission"))


def register_anhi_visit_routes(app, supabase_rest, require_participant,
                               require_researcher, participant_now, protocol_status):
    allowed_pathways = {"stroke", "cognitive"}

    def _participant_enrolments(participant_id, requested):
        rows = supabase_rest(
            "anhi_pathway_enrolments", "GET",
            query=urlencode({
                "select": "pathway_enrolment_id,pathway_code,participation_status,membership_id",
                "participant_id": f"eq.{participant_id}",
                "pathway_code": f"in.({','.join(requested)})",
                "participation_status": "in.(enrolled,active)",
                "limit": "10",
            }), prefer="return=representation"
        ) or []
        found = {row["pathway_code"]: row for row in rows}
        missing = [path for path in requested if path not in found]
        if missing:
            raise HTTPException(
                status_code=403,
                detail="Participant is not actively enrolled in: " + ", ".join(missing)
            )
        return found

    def _consent_allows_visit(participant_id, enrolment, pathway, requires_follow_up=False):
        consent_filters = {
            "select": "consent_id,follow_up_permission,consent_decision,approved_data_use_scopes",
            "order": "consent_date.desc,created_at.desc",
            "limit": "1",
        }
        if enrolment.get("membership_id"):
            consent_filters["membership_id"] = f"eq.{enrolment['membership_id']}"
        else:
            consent_filters["participant_id"] = f"eq.{participant_id}"
        consent = supabase_rest(
            "anhi_participant_consents", "GET",
            query=urlencode(consent_filters),
            prefer="return=representation"
        ) or []
        return _consent_allows_assessment(consent, pathway, requires_follow_up)

    def _write_visit(participant_id, payload, actor_role, actor_code):
        gate = protocol_status()
        if not gate.get("collection_enabled"):
            raise HTTPException(status_code=423, detail=gate.get("message", "Research collection is disabled."))
        requested = [str(x).strip().lower() for x in payload.pathways]
        if not requested or len(set(requested)) != len(requested) or any(x not in allowed_pathways for x in requested):
            raise HTTPException(status_code=422, detail="Select Stroke, Cognitive, or both pathways once each.")
        if payload.age_at_visit_years is not None and not 1 <= payload.age_at_visit_years <= 120:
            raise HTTPException(status_code=422, detail="Age at visit must be between 1 and 120.")
        if payload.age_precision not in {None, "exact", "estimated", "unknown"}:
            raise HTTPException(status_code=422, detail="Age precision is invalid.")
        if payload.site_id:
            try:
                UUID(payload.site_id)
            except Exception:
                raise HTTPException(status_code=422, detail="Site ID must be a valid UUID.")

        enrolments = _participant_enrolments(participant_id, requested)

        assessment_types = {}
        for pathway in requested:
            history = supabase_rest(
                "anhi_visit_pathways", "GET",
                query=urlencode({
                    "select": "pathway_assessment_type,pathway_completion_status",
                    "pathway_enrolment_id": f"eq.{enrolments[pathway]['pathway_enrolment_id']}",
                    "pathway_completion_status": "neq.cancelled",
                    "order": "created_at.desc",
                    "limit": "1",
                }), prefer="return=representation"
            ) or []
            assessment_types[pathway] = _classify_pathway_assessment(history)

        for pathway in requested:
            requires_follow_up = assessment_types[pathway] == "follow_up"
            if not _consent_allows_visit(participant_id, enrolments[pathway], pathway, requires_follow_up):
                permission = "future follow-up" if requires_follow_up else "study participation"
                raise HTTPException(status_code=403, detail=f"Current documented consent does not permit {pathway} {permission}.")

        prior = supabase_rest(
            "anhi_visits", "GET",
            query=urlencode({
                "select": "visit_id,visit_sequence,visit_date",
                "participant_id": f"eq.{participant_id}",
                "visit_completion_status": "neq.cancelled",
                "order": "visit_sequence.desc",
                "limit": "1",
            }), prefer="return=representation"
        ) or []
        sequence = int(prior[0]["visit_sequence"]) + 1 if prior else 1
        profile = supabase_rest(
            "anhi_participant_profile_versions", "GET",
            query=urlencode({
                "select": "profile_version_id",
                "participant_id": f"eq.{participant_id}",
                "effective_to": "is.null",
                "order": "effective_from.desc",
                "limit": "1",
            }), prefer="return=representation"
        ) or []
        visit_row = {
            "participant_id": participant_id,
            "visit_sequence": sequence,
            "profile_version_id": profile[0]["profile_version_id"] if profile else None,
            "visit_date": payload.visit_date.isoformat(),
            "age_at_visit_years": payload.age_at_visit_years,
            "age_precision": payload.age_precision,
            "site_id": payload.site_id,
            "assessor_code": (payload.assessor_code or actor_code or "")[:120] or None,
            "visit_completion_status": "draft",
            "source_record_reference": (payload.source_record_reference or "")[:160] or None,
        }
        created = supabase_rest("anhi_visits", "POST", [visit_row], prefer="return=representation") or []
        if not created:
            raise HTTPException(status_code=502, detail="Visit could not be created.")
        visit = created[0]
        visit_id = visit["visit_id"]
        created_pathways = []
        try:
            for pathway in requested:
                assessment_type = assessment_types[pathway]
                row = {
                    "visit_id": visit_id,
                    "participant_id": participant_id,
                    "pathway_enrolment_id": enrolments[pathway]["pathway_enrolment_id"],
                    "pathway_code": pathway,
                    "pathway_assessment_type": assessment_type,
                    "pathway_completion_status": "in_progress",
                }
                inserted = supabase_rest("anhi_visit_pathways", "POST", [row], prefer="return=representation") or []
                if not inserted:
                    raise RuntimeError(f"{pathway} pathway visit could not be created")
                created_pathways.append(inserted[0])
                data = payload.assessments.get(pathway, {})
                if not isinstance(data, dict):
                    raise HTTPException(status_code=422, detail=f"{pathway} assessment must be an object.")
                safe = _clean_payload(data)
                if safe:
                    assessment_row = {
                        "visit_id": visit_id,
                        "pathway_code": pathway,
                        "payload_schema_version": "1.0",
                        "assessment_data": safe,
                        "recorded_by_role": actor_role,
                    }
                    supabase_rest("anhi_visit_assessment_payloads", "POST", [assessment_row], prefer="return=minimal")
                _write_structured_measurements(supabase_rest, visit_id, pathway, safe, payload.visit_date)
            # Write the audit event before changing completion states. If audit
            # persistence fails, the visit and its pathways remain visibly unfinished.
            supabase_rest(
                "anhi_audit_events", "POST",
                [{
                    "entity_table": "anhi_visits", "entity_id": visit_id,
                    "action": "insert", "actor_role": actor_role,
                    "actor_code": (actor_code or participant_id)[:120],
                    "reason": "ANHI longitudinal visit submitted",
                    "safe_metadata": {"visit_sequence": sequence, "pathways": requested},
                }], prefer="return=minimal"
            )
            for item in created_pathways:
                supabase_rest(
                    "anhi_visit_pathways", "PATCH",
                    {"pathway_completion_status": "submitted", "completed_at": participant_now()},
                    query=urlencode({"visit_pathway_id": f"eq.{item['visit_pathway_id']}"}),
                    prefer="return=minimal"
                )
                if item["pathway_assessment_type"] == "follow_up":
                    schedules = supabase_rest(
                        "anhi_follow_up_schedule", "GET",
                        query=urlencode({
                            "select": "follow_up_id,follow_up_sequence",
                            "pathway_enrolment_id": f"eq.{item['pathway_enrolment_id']}",
                            "follow_up_status": "in.(scheduled,rescheduled)",
                            "order": "follow_up_sequence.asc",
                            "limit": "1",
                        }), prefer="return=representation"
                    ) or []
                    if schedules:
                        supabase_rest(
                            "anhi_follow_up_schedule", "PATCH",
                            {"follow_up_status": "completed", "completed_visit_pathway_id": item["visit_pathway_id"]},
                            query=urlencode({"follow_up_id": f"eq.{schedules[0]['follow_up_id']}"}),
                            prefer="return=minimal"
                        )
            # Mark the parent encounter submitted only after pathway and
            # follow-up updates have succeeded.
            supabase_rest(
                "anhi_visits", "PATCH",
                {"visit_completion_status": "submitted", "submitted_at": participant_now()},
                query=urlencode({"visit_id": f"eq.{visit_id}", "visit_completion_status": "eq.draft"}),
                prefer="return=minimal"
            )
        except Exception as exc:
            # Keep partial failures visible as drafts for controlled recovery; never fabricate a completed visit.
            raise HTTPException(status_code=502, detail=f"Visit {visit_id} remains a draft because one or more assessment records could not be saved. Retry or ask an authorised researcher to review it. ({type(exc).__name__})")
        return {
            "saved": True, "visit_id": visit_id, "visit_sequence": sequence,
            "visit_date": payload.visit_date.isoformat(),
            "pathways": [
                {"pathway": row["pathway_code"], "visit_type": row["pathway_assessment_type"]}
                for row in created_pathways
            ],
        }

    @app.post("/participants/visits")
    def participant_submit_visit(payload: ANHIVisitCreate, authorization: Optional[str] = Header(default=None)):
        claims = require_participant(authorization)
        return _write_visit(claims["participant_id"], payload, "participant", claims["participant_code"])

    @app.post("/research/participants/{participant_id}/visits")
    def researcher_submit_visit(participant_id: str, payload: ANHIVisitCreate, authorization: Optional[str] = Header(default=None)):
        researcher = require_researcher(authorization)
        participant = supabase_rest(
            "anhi_participants", "GET",
            query=urlencode({"select": "participant_id,registry_status", "participant_id": f"eq.{participant_id}", "registry_status": "eq.active", "limit": "1"}),
            prefer="return=representation"
        ) or []
        if not participant:
            raise HTTPException(status_code=404, detail="Active ANHI participant was not found.")
        return _write_visit(participant_id, payload, "researcher", str(researcher.get("sub", "researcher")))

    @app.get("/participants/visits/history")
    def participant_visit_history(authorization: Optional[str] = Header(default=None), limit: int = 50):
        claims = require_participant(authorization)
        return _visit_history(supabase_rest, claims["participant_id"], limit)

    @app.get("/research/participants/{participant_id}/visits")
    def researcher_visit_history(participant_id: str, authorization: Optional[str] = Header(default=None), limit: int = 100):
        require_researcher(authorization)
        return _visit_history(supabase_rest, participant_id, limit)

    @app.patch("/research/follow-ups/{follow_up_id}/status")
    def researcher_update_followup_status(follow_up_id: str, payload: ANHIFollowUpStatusUpdate, authorization: Optional[str] = Header(default=None)):
        researcher = require_researcher(authorization)
        allowed = {"missed", "rescheduled", "lost_to_follow_up", "withdrawn", "deceased", "cancelled"}
        if payload.status not in allowed:
            raise HTTPException(status_code=422, detail="Follow-up status must be missed, rescheduled, lost_to_follow_up, withdrawn, deceased, or cancelled.")
        rows = supabase_rest(
            "anhi_follow_up_schedule", "GET",
            query=urlencode({"select": "follow_up_id,completed_visit_pathway_id", "follow_up_id": f"eq.{follow_up_id}", "limit": "1"}),
            prefer="return=representation"
        ) or []
        if not rows:
            raise HTTPException(status_code=404, detail="Follow-up schedule entry was not found.")
        if rows[0].get("completed_visit_pathway_id"):
            raise HTTPException(status_code=409, detail="A completed follow-up cannot be changed to a missed status.")
        supabase_rest(
            "anhi_follow_up_schedule", "PATCH",
            {"follow_up_status": payload.status, "status_reason_code": (payload.reason_code or "")[:100] or None,
             "recorded_by_staff_code": str(researcher.get("sub", "researcher"))[:120], "updated_at": participant_now()},
            query=urlencode({"follow_up_id": f"eq.{follow_up_id}"}),
            prefer="return=minimal"
        )
        return {"updated": True, "follow_up_id": follow_up_id, "status": payload.status}


def _write_structured_measurements(supabase_rest, visit_id, pathway, data, visit_date):
    if not isinstance(data, dict):
        return
    observed_at = datetime.combine(visit_date, datetime.min.time(), tzinfo=timezone.utc).isoformat()
    if pathway == "stroke":
        readings = data.get("blood_pressure_readings")
        if isinstance(readings, list):
            rows = []
            for index, reading in enumerate(readings[:5], start=1):
                if not isinstance(reading, dict):
                    continue
                systolic = reading.get("systolic_mmhg")
                diastolic = reading.get("diastolic_mmhg")
                if systolic is None or diastolic is None:
                    continue
                rows.append({
                    "visit_id": visit_id, "reading_number": index,
                    "systolic_mmhg": systolic, "diastolic_mmhg": diastolic,
                    "pulse_rate_bpm": reading.get("pulse_rate_bpm"),
                    "measurement_arm": reading.get("measurement_arm"),
                    "posture": reading.get("posture"), "measured_at": observed_at,
                })
            if rows:
                supabase_rest("anhi_blood_pressure_measurements", "POST", rows, prefer="return=minimal")
        glucose = data.get("glucose")
        if isinstance(glucose, dict) and glucose.get("result_value") is not None:
            supabase_rest("anhi_glucose_measurements", "POST", [{
                "visit_id": visit_id, "test_type": glucose.get("test_type", "random"),
                "result_value": glucose["result_value"], "result_unit": glucose.get("result_unit", "mmol/L"),
                "sample_type": glucose.get("sample_type"), "measured_at": observed_at,
                "method_or_device": glucose.get("method_or_device"),
            }], prefer="return=minimal")
    if pathway == "cognitive":
        instruments = data.get("cognitive_instruments")
        if isinstance(instruments, list):
            for item in instruments[:20]:
                if not isinstance(item, dict) or not item.get("instrument_code"):
                    continue
                supabase_rest("anhi_cognitive_test_records", "POST", [{
                    "visit_id": visit_id,
                    "instrument_code": str(item["instrument_code"])[:80],
                    "instrument_version": str(item.get("instrument_version") or "unspecified")[:80],
                    "language_code": str(item.get("language_code") or "")[:12] or None,
                    "respondent_type": item.get("respondent_type", "participant"),
                    "total_score": item.get("total_score"),
                    "maximum_score": item.get("maximum_score"),
                    "completion_status": item.get("completion_status", "complete"),
                    "assessor_code": str(item.get("assessor_code") or "")[:120] or None,
                    "administered_at": observed_at,
                }], prefer="return=minimal")


def _visit_history(supabase_rest, participant_id, limit):
    safe_limit = max(1, min(int(limit), 100))
    visits = supabase_rest(
        "anhi_visits", "GET",
        query=urlencode({
            "select": "visit_id,visit_sequence,visit_date,visit_completion_status,site_id,created_at,submitted_at",
            "participant_id": f"eq.{participant_id}",
            "order": "visit_date.desc,visit_sequence.desc",
            "limit": str(safe_limit),
        }), prefer="return=representation"
    ) or []
    output = []
    for visit in visits:
        pathways = supabase_rest(
            "anhi_visit_pathways", "GET",
            query=urlencode({
                "select": "pathway_code,pathway_assessment_type,pathway_completion_status,completed_at",
                "visit_id": f"eq.{visit['visit_id']}",
                "limit": "5",
            }), prefer="return=representation"
        ) or []
        assessments = supabase_rest(
            "anhi_visit_assessment_payloads", "GET",
            query=urlencode({
                "select": "pathway_code,payload_schema_version,assessment_data,created_at",
                "visit_id": f"eq.{visit['visit_id']}",
                "limit": "5",
            }), prefer="return=representation"
        ) or []
        bp = supabase_rest(
            "anhi_blood_pressure_measurements", "GET",
            query=urlencode({"select": "reading_number,systolic_mmhg,diastolic_mmhg,pulse_rate_bpm,measured_at", "visit_id": f"eq.{visit['visit_id']}", "order": "reading_number.asc", "limit": "10"}),
            prefer="return=representation"
        ) or []
        glucose = supabase_rest(
            "anhi_glucose_measurements", "GET",
            query=urlencode({"select": "test_type,result_value,result_unit,measured_at", "visit_id": f"eq.{visit['visit_id']}", "limit": "10"}),
            prefer="return=representation"
        ) or []
        cognitive = supabase_rest(
            "anhi_cognitive_test_records", "GET",
            query=urlencode({"select": "instrument_code,instrument_version,total_score,maximum_score,completion_status,administered_at", "visit_id": f"eq.{visit['visit_id']}", "limit": "20"}),
            prefer="return=representation"
        ) or []
        output.append({
            **visit, "pathways": pathways, "assessments": assessments,
            "blood_pressure_readings": bp, "glucose_measurements": glucose,
            "cognitive_tests": cognitive,
        })
    return {"count": len(output), "visits": output}
