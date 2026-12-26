# ANHI Dementia and Cognitive Health: Longitudinal Data Model

**Status:** Design specification for review before database implementation  
**Scope:** Participant-centred cognitive health and dementia follow-up, with a shared participant/visit structure that can later support the wider ANHI stroke and other health pathways.

## 1. Design decision

ANHI must store a person separately from each assessment performed on that person.

- A **participant** is one enrolled person and has one persistent participant identifier for the lifetime of that person's record in the relevant ANHI study.
- A **visit** is one actual assessment encounter and has its own unique visit identifier.
- One participant can have a baseline visit, several follow-up visits, and unscheduled visits. Ten visits still represent one participant.
- Cognitive, functional, caregiver, vascular, referral, and clinical-outcome information is linked to the relevant visit or participant. It is not stored by creating a new participant for each encounter.

The recommended architecture is relational and longitudinal. It is not a single wide table and it is not a JSON-only record. Repeated measurements and multiple instruments need their own linked records so that their dates, versions, units, respondents, and provenance remain clear.

## 2. Current backend boundary

The current backend migration defines a general public assessment log named neurohealth_public_assessments. It stores an assessment type, date, location fields, model metadata, and a JSON payload. It is deliberately restricted to backend service-role access.

That public assessment log should remain separate from the proposed longitudinal research registry. It is suitable for recording a public screening or other stand-alone app interaction; it is not sufficient as the master record for a consented participant with repeated visits, clinical outcomes, caregiver reports, and follow-up history.

The proposed tables below are additive. This specification does not alter or delete existing public assessment, historical pain-study, stroke, cognitive, or other records.

## 3. Logical relationship model

The principal relationships are:

- One participant has many visits.
- One participant has many scheduled follow-up records, clinical outcomes, and referrals.
- One actual visit can have multiple blood-pressure readings, glucose measurements, vascular risk-factor observations, cognitive test records, functional assessment records, caregiver reports, and referrals.
- One cognitive test record can have multiple domain scores and, where permitted, item-level responses.
- One participant belongs to one machine-learning split for a given dataset release. All visits and derived records for that participant inherit that split.

Conceptually:

    SITE 1 ─── many PARTICIPANTS 1 ─── many VISITS
                                  │           ├── VASCULAR MEASUREMENTS
                                  │           ├── COGNITIVE TEST RECORDS ─── DOMAIN SCORES
                                  │           ├── FUNCTIONAL ASSESSMENTS
                                  │           ├── CAREGIVER REPORTS
                                  │           └── REFERRALS
                                  ├── FOLLOW-UP SCHEDULE
                                  ├── CLINICAL OUTCOMES
                                  ├── MODEL PREDICTIONS
                                  └── DATASET SPLIT ASSIGNMENT

## 4. Core tables and required data

### A. sites

Supports a multi-site and multi-country African programme.

| Field | Purpose |
|---|---|
| site_id | Primary key |
| site_code | Short, unique site code |
| site_name | Approved site name |
| country_code | Standard country code |
| administrative_region | State, province, or equivalent |
| site_status | Active or inactive |

A site code is part of the participant's display code, not a substitute for the internal identifier.

### B. participants

One row per enrolled person. This is the master record and must never be duplicated because a new assessment has occurred.

| Field | Purpose |
|---|---|
| participant_id | Persistent internal UUID primary key |
| participant_code | Unique, human-readable coded identifier, generated without using the person's name, phone number, or date of birth |
| site_id | Site where the person was enrolled |
| cohort_code | Study or recruitment cohort |
| enrolment_date | Date first enrolled |
| participant_status | Active, withdrawn, lost_to_follow_up, or deceased |
| status_effective_date | Date the current status took effect |
| age_at_enrolment or restricted date-of-birth field | Baseline age information, collected according to the approved protocol |
| sex and other approved baseline descriptors | Stable participant descriptors, only where justified by the protocol |
| created_at / updated_at | Record timestamps |

The participant code is pseudonymous, not anonymous. Direct identifiers must not be embedded in it. Any name, phone number, address, next-of-kin details, or other re-identification key must be held in a separate, encrypted linkage store with more restrictive permissions. The research and analytics tables should use participant_id only.

### C. visits

One row for each actual assessment encounter.

| Field | Purpose |
|---|---|
| visit_id | Unique UUID primary key |
| participant_id | Foreign key to participants |
| visit_sequence | Sequence within that participant, such as 1, 2, 3 |
| visit_date | Actual date the assessment took place |
| assessment_type | baseline, follow_up, or unscheduled |
| site_id | Site where this visit occurred; supports transfer between sites |
| assessor_code | Coded staff identifier |
| visit_completion_status | Draft, submitted, or locked data-entry state |
| source_record_reference | Optional reference to the original paper or legacy record |
| created_at / submitted_at | Audit timestamps |

Recommended constraints:

- Every visit must reference exactly one existing participant.
- visit_id is unique.
- visit_sequence is unique within a participant.
- Only one baseline visit is allowed per participant unless a documented protocol exception is approved.
- visit_date is the actual assessment date. It must not be populated with a planned date or data-entry date.
- A participant can have many follow-up and unscheduled visits.

A missed appointment is not an assessment visit and must not create a completed visit record with fabricated clinical measurements.

### D. follow_up_schedule

Tracks the planned follow-up cycle and its outcome, including missed visits where no assessment record exists.

| Field | Purpose |
|---|---|
| follow_up_id | Unique primary key |
| participant_id | Participant being followed |
| follow_up_sequence | Planned follow-up sequence |
| planned_due_date | Expected date or window for follow-up |
| contact_date | Date follow-up contact or attempt occurred |
| follow_up_status | scheduled, completed, missed, withdrawn, lost_to_follow_up, deceased, or rescheduled |
| completed_visit_id | Nullable link to visits when an assessment was completed |
| status_reason_code | Standard reason where applicable |
| recorded_by | Coded staff identifier |
| recorded_at | Timestamp |

The status meanings must be applied consistently:

- **Completed:** the follow-up assessment occurred and links to an actual visit.
- **Missed:** the due date passed without a completed assessment. No clinical visit is created for that missed appointment.
- **Withdrawn:** the participant withdrew from further participation. Record the effective date and the permitted scope of continued data use according to the consent and ethics protocol.
- **Lost to follow-up:** the protocol-defined contact attempts and time window were exhausted. This must not be used as a synonym for one missed appointment.
- **Deceased:** death has been reported or verified, with the date and source recorded where available. No further routine follow-up should be scheduled.
- **Scheduled / rescheduled:** the next follow-up is pending or has been moved to a new date.

A separate follow_up_attempts table is recommended if ANHI needs to record multiple calls, messages, home visits, or other contact attempts for one scheduled follow-up. It should store attempt date, method, outcome code, and staff code, not unnecessary personal details.

The participant's current participant_status is a summary of their overall follow-up state. The follow_up_schedule table preserves the history of each planned follow-up cycle. These two concepts must not be collapsed into one field.

### E. vascular_assessments and measurements

Stroke-related and vascular information is recorded at the visit where it was measured or confirmed.

**blood_pressure_measurements** should allow more than one reading per visit.

| Field | Purpose |
|---|---|
| bp_measurement_id | Unique primary key |
| visit_id | Visit foreign key |
| reading_number | First, second, third, etc. |
| systolic_mmhg | Systolic pressure |
| diastolic_mmhg | Diastolic pressure |
| pulse_rate_bpm | Optional pulse |
| arm / posture | Measurement context |
| measured_at | Actual measurement time |
| device_code | Device identifier or approved device type |

**glucose_measurements** should include visit_id, test type (for example fasting or random), numeric result, unit, sample type, measurement date/time, and method/device. The test type and unit must be stored; a glucose value without those details is incomplete.

**vascular_risk_factor_observations** should store coded risk factors and their status/value at a particular visit. Examples include hypertension history, diabetes history, dyslipidaemia, smoking, alcohol use, physical activity, and prior vascular events. Each observation should include the source (participant report, caregiver report, clinical record, measurement, or clinician assessment), observation date, and certainty where relevant.

Do not store several repeated blood-pressure or glucose readings in a single text field or overwrite the previous visit's value.

### F. cognitive_test_records

One row for each cognitive instrument administered at a visit. A visit can contain multiple instruments, and a participant can complete different instruments at later visits.

| Field | Purpose |
|---|---|
| cognitive_test_id | Unique primary key |
| visit_id | Visit foreign key |
| instrument_code | For example MMSE, AD8, or IQCODE |
| instrument_version | Exact form/version |
| language_code | Language in which it was administered |
| respondent_type | Participant, caregiver/informant, or other approved respondent |
| respondent_code | Coded respondent reference where applicable |
| total_score | Recorded total score, where applicable |
| maximum_score | Maximum possible score for that instrument |
| completion_status | Complete, partial, not completed, or invalid |
| missing_reason_code | Reason for missing or incomplete result |
| assessor_code | Coded administrator |
| administered_at | Date/time of administration |

The instrument name, version, language, respondent, and scoring range must accompany the score. Scores from different instruments or versions must not be treated as interchangeable.

**cognitive_domain_scores** stores domain-level results linked to cognitive_test_id. Each row should identify the domain code, raw score, maximum score, and any instrument-specific normalized score. Domain definitions and scoring rules must be versioned.

An optional **cognitive_item_responses** table can store item-level responses where the instrument licence, consent, ethics approval, and data-collection protocol permit it. If item-level data are not approved, store only the approved summary scores.

Missing tests must remain missing with a reason code. Do not insert a default score to make a record appear complete.

### G. functional_assessments

Functional status is related to, but distinct from, cognitive test performance.

Each row should include functional_assessment_id, visit_id, instrument_code, instrument_version, language_code, respondent_type, total_score, maximum_score, completion_status, missing_reason_code, assessor_code, and administered_at.

**functional_domain_scores** stores task or domain-level results, such as the individual activities covered by the approved ADL or IADL instrument. Keep the instrument's actual scoring method and version. Do not assume that all functional instruments use the same scale or direction.

### H. caregiver_reports

Stores observations reported by a caregiver or informant, particularly changes since the preceding visit.

| Field | Purpose |
|---|---|
| caregiver_report_id | Unique primary key |
| visit_id | Visit at which the report was collected |
| respondent_code | Pseudonymous caregiver/informant code |
| relationship_code | Relationship to participant |
| report_period_start / report_period_end | Period covered by the report |
| change_since_previous_visit | Yes, no, or unable to determine |
| change_direction | Improved, unchanged, worsened, or unclear |
| reported_change_domains | Structured domain codes |
| report_instrument_code / version | Instrument where a standard tool was used |
| report_summary | Restricted, concise notes only where necessary |
| recorded_at | Timestamp |

A caregiver may be the same or a different person at later visits. The respondent must therefore be identifiable through a coded reference, without putting caregiver names or contact information in the analytical record. Where an AD8 or IQCODE is administered, its formal score belongs in cognitive_test_records; the caregiver narrative/change history belongs here.

### I. clinical_outcomes

This table records actual clinical outcomes and clinician-confirmed diagnoses. It is the reference-standard outcome source for dementia/cognitive validation, not the model's prediction output.

| Field | Purpose |
|---|---|
| clinical_outcome_id | Unique primary key |
| participant_id | Participant foreign key |
| visit_id | Nullable visit link; an event may occur between scheduled visits |
| outcome_date | Date the diagnosis/event occurred or was established |
| outcome_type | Diagnosis, stroke/TIA, hospitalisation, death, or other approved event |
| diagnosis_or_event_code | Standard code where available |
| diagnosis_or_event_label | Human-readable label |
| confirmation_status | Suspected, probable, confirmed, ruled_out, or unknown |
| confirming_clinician_code | Coded clinician reference |
| clinician_role / specialty | Professional role |
| reference_standard_criteria | Diagnostic criteria and version used |
| evidence_source | Clinical examination, clinical history, neuropsychological assessment, imaging, medical record, or other source |
| confirmation_date | Date the outcome was confirmed |
| index_test_blinding_status | Whether the clinician was blinded to screening/index-test results, or unknown |
| adjudication_notes | Restricted concise notes, where necessary |

A screening classification, MMSE score, AD8 score, model probability, or automated result must never be silently converted into a clinician-confirmed dementia diagnosis. The model prediction and the clinical reference standard are stored separately.

Where the research protocol requires independent clinical diagnosis, record the diagnosing clinician and the diagnostic criteria used. Record whether the diagnosing clinician was blinded to the index tests. If the source record does not establish this, store unknown rather than assuming blinding.

### J. referrals

One row per referral issued.

| Field | Purpose |
|---|---|
| referral_id | Unique primary key |
| participant_id | Participant foreign key |
| source_visit_id | Visit that triggered the referral |
| referral_date | Date issued |
| referral_reason_code | Reason for referral |
| destination_type / facility_code | Referral destination |
| urgency | Approved urgency category |
| referral_status | Issued, pending, attended, not_attended, cancelled, or unknown |
| attendance_date | Date attended, if known |
| findings_summary | Concise findings from the receiving service |
| recorded_by / recorded_at | Audit information |

Referral attendance is not the same as research follow-up status. A participant may attend a referral but miss a research follow-up, or vice versa. If multiple contacts or updates are required, use a linked referral_updates table rather than overwriting the referral history.

### K. model_predictions

Stores the result of each model run separately from clinical outcomes.

Include prediction_id, participant_id, source_visit_id, model_name, model_version, target/outcome definition, input_schema_version, predicted score/probability, threshold/version used, output category, prediction timestamp, and run status.

This table supports auditability and model monitoring. A model prediction must not become a clinical diagnosis or be used as the reference-standard label for its own validation.

### L. ml_dataset_assignments

Stores the partition assignment at participant level, not visit level.

| Field | Purpose |
|---|---|
| dataset_release_id | Frozen dataset/version identifier |
| participant_id | Participant assigned to the dataset |
| split_name | Train, validation, test, or external_holdout |
| assignment_method | Group-based splitting method |
| random_seed | Seed used, where applicable |
| assignment_date | Timestamp |
| assignment_notes | Documented exception or rationale |

Required constraint: each participant can have only one split assignment within a dataset release. Enforce uniqueness on dataset_release_id plus participant_id. Do not create one split row per visit.

### M. audit and provenance

The design should include an audit trail for creation, editing, correction, and locking of records. At minimum record table/entity, record identifier, action, timestamp, coded user/staff identifier, and correction reason. Corrections should be traceable; do not silently overwrite historical clinical values.

For imported legacy datasets, retain source dataset, source participant reference, source record reference, import date, original variable name, original value, and transformation/mapping version. Preserve the original values or a reproducible source extract; do not overwrite them with harmonised values.

## 5. Machine-learning split and leakage controls

This is a non-negotiable design rule:

**All records belonging to one participant must stay in one partition for a given dataset release.**

If participant ANHI-X has a baseline record and five follow-up visits, all six visits and their linked cognitive tests, functional scores, caregiver reports, and outcomes must remain in the same training, validation, or test partition.

Implementation rules for future model development:

1. Assign the split using participant_id, never visit_id or individual assessment rows.
2. Use group-aware splitting, such as GroupShuffleSplit or StratifiedGroupKFold, where the study design and class counts permit it. Stratification should be performed at participant level.
3. Store the assignment once per participant and dataset release. Every derived visit-level modelling row inherits that assignment.
4. Keep participants from an external validation cohort or held-out site entirely outside model development and threshold selection.
5. Fit imputation, scaling, feature selection, calibration, and class-balancing steps using the training data or training fold only.
6. Define the prediction index date and prediction horizon. Exclude measurements, caregiver reports, diagnoses, referrals, and other information recorded after the index date when predicting an earlier outcome.
7. Never use participant_id, visit_id, names, phone numbers, or other record identifiers as predictors.
8. Record dataset release, cohort definition, inclusion/exclusion rules, split seed, feature definitions, outcome definition, and model version so an analysis can be reproduced.

A random row-level train/test split is not acceptable for this longitudinal dataset. It can place visits from the same person in both sets and produce overly optimistic performance.

## 6. Dementia reference-standard and cohort harmonisation safeguards

The database must preserve the distinction between:

- **Index assessments:** screening and cognitive instruments such as MMSE, AD8, IQCODE, and functional instruments.
- **Clinical reference standard:** diagnosis established by an appropriately qualified clinician using the documented diagnostic criteria and clinical evidence.
- **Model output:** a probability, score, or category generated by a named model version.

These are different data sources and must remain separate fields/tables.

For every imported or newly collected cohort, retain the eligibility rules, age range, recruitment site, diagnostic criteria, instrument versions, language, assessor role, and source. If an imported cohort contains records outside its stated age eligibility or has a different diagnostic process, flag and reconcile that discrepancy before combining cohorts or using them for validation. Do not repair inconsistencies by silently recoding ages, diagnoses, or test scores.

A participant's later visits must not be used as independent new people to inflate the sample size. Report both the number of unique participants and the number of visit/assessment records.

## 7. Security, privacy, and access

Cognitive and clinical information is sensitive research data.

- Enable row-level security on the new longitudinal tables.
- Do not grant direct anonymous/public access to participant-level data.
- Route authorised writes and reads through the backend with server-side access controls; do not expose a service-role secret in the browser.
- Separate the identity-linkage store from the research/analytics schema.
- Apply least-privilege roles for data entry, clinical review, research analysis, and system administration.
- Record access and amendments where required by the approved governance protocol.
- Define retention, withdrawal, export, backup, and deletion/anonymisation procedures before deployment.
- Use coded staff and clinician references in analytical tables.

The exact consent version, permitted follow-up, data-sharing permissions, and withdrawal handling must follow the approved study protocol and ethics decision. The database should record the applicable consent/protocol reference without copying direct identifiers into the research tables.

## 8. Data quality rules to enforce

Before records can be marked submitted or locked:

- participant_id must exist before a visit can be saved.
- Every actual visit must have a visit_date and assessment_type.
- A follow-up record marked completed must link to a real visit for the same participant.
- A missed follow-up must not contain fabricated assessment scores.
- A deceased participant must not receive future routine follow-up tasks after the recorded death date.
- Test scores must be within the documented range for the exact instrument and version.
- Units and measurement context are mandatory for numeric laboratory/clinical measurements.
- Missing, not assessed, refused, and invalid are different states and must not be represented as zero.
- Dates must be chronologically plausible; data-entry timestamp must not replace the event or assessment date.
- A participant's visit sequence and participant code must be unique within their defined scope.
- The database and dashboards must display unique participant counts separately from visit counts.

## 9. Implementation sequence after design approval

1. Confirm the study's code lists, instrument versions, age eligibility, follow-up windows, diagnosis criteria, and consent/retention rules.
2. Create and review the PostgreSQL/Supabase migrations for sites, participants, visits, follow-up tracking, and audit/provenance.
3. Add visit-linked clinical modules: vascular measurements, cognitive tests, functional assessments, caregiver reports, clinical outcomes, and referrals.
4. Add secure API endpoints and role-specific permissions. Keep public screening writes separate from longitudinal participant records.
5. Add data validation and duplicate detection before importing legacy records.
6. Import a small, de-identified pilot extract and reconcile participant counts, visit counts, missingness, and clinical outcomes.
7. Test participant-level split assignment and leakage checks before any model training or validation.
8. Complete access-control, backup/restore, audit, and user-acceptance tests before production use.

## 10. Design decisions to carry forward

The following are the recommended fixed design decisions:

- One persistent participant record per person.
- One unique visit record per actual assessment encounter.
- Baseline, follow-up, and unscheduled are visit types.
- Planned/missed follow-ups are tracked separately from completed assessment visits.
- Clinical variables and test results are linked to the visit on which they were measured.
- Clinical diagnoses and outcomes are distinct from screening results and model predictions.
- Repeated measurements are stored as repeated child records, not overwritten.
- The identity key is held separately from coded research data.
- Machine-learning partitions are assigned once per participant per dataset release.
- Existing public anonymous assessment logging remains separate and unchanged.

This is a database design specification only. No production schema, database migration, API endpoint, frontend workflow, or model retraining is implemented by this document.
