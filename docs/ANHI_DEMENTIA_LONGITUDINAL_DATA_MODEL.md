# ANHI Stroke and Cognitive Health: Participant Accounts and Longitudinal Data Model

**Status:** Design specification for review before database implementation  
**Scope:** One participant registry and reusable login for the shared ANHI profile, with separate longitudinal Stroke Health and Cognitive Health (including dementia screening/follow-up) pathways. A participant may enrol in either pathway or both.

## 1. Design decision

ANHI must store a person separately from each assessment performed on that person. The shared participant account and saved profile must work across both Stroke Health and Cognitive Health; neither pathway should create a second participant record.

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

- One participant can belong to one or more study cohorts through explicit cohort-membership records.
- One participant has one persistent account/profile identity and may enrol in Stroke Health, Cognitive Health, or both.
- One participant has many visits.
- Each pathway enrolment has its own follow-up schedule and participation status.
- One participant has many clinical outcomes and referrals.
- One actual visit can have multiple blood-pressure readings, glucose measurements, vascular risk-factor observations, cognitive test records, functional assessment records, caregiver reports, and referrals.
- One cognitive test record can have multiple domain scores and, where permitted, item-level responses.
- One participant belongs to one machine-learning split for a given dataset release. All visits and derived records for that participant inherit that split.

Conceptually:

    PARTICIPANT 1 ─── 1 PARTICIPANT ACCOUNT
          │          ├── many PROFILE VERSIONS
          │          ├── STROKE PATHWAY ENROLMENT ─── STROKE FOLLOW-UP SCHEDULE
          │          ├── COGNITIVE PATHWAY ENROLMENT ─── COGNITIVE FOLLOW-UP SCHEDULE
          │          ├── many VISITS ─── VISIT PATHWAYS (stroke, cognitive, or both)
          │          │      ├── VASCULAR MEASUREMENTS
          │          │      ├── COGNITIVE TESTS ─── DOMAIN SCORES
          │          │      ├── FUNCTIONAL ASSESSMENTS
          │          │      ├── CAREGIVER REPORTS
          │          │      └── REFERRALS
          │          ├── COHORT MEMBERSHIPS / CONSENT HISTORY
          │          ├── CLINICAL OUTCOMES / MODEL PREDICTIONS
          │          └── DATASET SPLIT ASSIGNMENT (per participant)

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
| enrolment_site_id | Site where the person first entered the ANHI registry |
| registry_status | Active, restricted, or deceased at the registry level |
| status_effective_date | Date the registry status took effect |
| age_at_enrolment or restricted date-of-birth field | Baseline age information, collected according to the approved protocol |
| sex and other approved baseline descriptors | Stable participant descriptors, only where justified by the protocol |
| created_at / updated_at | Record timestamps |

The participant code is pseudonymous, not anonymous. Direct identifiers must not be embedded in it. Any name, phone number, address, next-of-kin details, or other re-identification key must be held in a separate, encrypted linkage store with more restrictive permissions. The research and analytics tables should use participant_id only.




### Participant account and secure return access

The public participant journey should support a persistent account. Registration is not repeated each time a participant returns.

**Recommended participant-facing credential:** generate a unique ANHI Participant ID (for example, a non-sequential code such as `ANH-7K4P-9Q2M`) and give it to the participant. The participant uses this ID as the login name and creates a private password during first-time activation. The ID is an identifier, not a password or a secret. A separate one-time activation code may be provided at registration and must expire after use or a short validity window.

The participant must not be asked to use their name, date of birth, telephone number, or other personal information as their password. A verified email/phone one-time code can be offered as an alternative or recovery factor where available. For participants without reliable personal email/phone access, an authorised site worker can issue a time-limited activation code after the approved identity-verification process.

**Two supported registration routes (both are first-class):**

1. **Self-registration:** a participant starts registration from the public ANHI app. The system creates a pending registration/account activation, verifies an approved contact method or approved alternative identity-verification route, checks for a possible existing participant using the approved duplicate-resolution process, and then creates or links the one participant record and account. The participant receives their ANHI Participant ID and sets their own password.
2. **Staff-assisted registration:** an authorised researcher or field worker registers a participant during an approved field visit. The staff member verifies the participant according to the site's approved SOP, creates or links the same participant/account structure, and gives the participant their ANHI Participant ID plus a single-use activation code through a secure handover. The participant sets their own password. Staff must never create, view, or retain the participant's permanent password.

Both routes must call the same server-side participant identity and account service and produce the same participant account, saved shared profile, pathway enrolment options, and subsequent login experience. Store registration_method (`self_service` or `staff_assisted`), registered_by_staff_code where applicable, verification_method, verification_status, and timestamps as provenance. A registration route must not create a second participant if the person already has an ANHI account.

For self-registration, keep an unverified registration request separate from the active participant record until the minimum verification and duplicate checks pass. For staff-assisted registration, record the staff verifier and site. Do not automatically merge two records on name, phone number, or date of birth alone; ambiguous matches require an authorised, audited review. A participant who already has an account should recover or sign in to that account rather than start a fresh one.

Registration and account activation are not, by themselves, research consent or study enrolment. Apply the approved consent and protocol requirements before collecting or using research data, scheduling research follow-up, or enabling pathway activities that require consent. Public self-screening and consented longitudinal research participation must remain clearly distinguished.

**Suggested data components:**

- **participant_accounts:** one account per participant, with account_id, participant_id (unique foreign key), authentication_subject_id where a managed identity provider is used, account_status (pending_activation, active, locked, disabled), registration_method (self_service or staff_assisted), registered_by_staff_code where applicable, verification_method/status, created_at, activated_at, last_login_at, and credential_recovery state. Do not store a plaintext password or permanent activation code.
- **participant_registration_requests:** short-lived pending self-registration requests, containing only the minimum data needed for contact verification and duplicate review, request status, expiry, and timestamps. Avoid creating a permanent participant row until required checks pass; delete or minimise abandoned request data according to the retention policy.
- **participant_login_identifiers:** unique ANHI Participant ID plus optional verified email/phone login identifiers. Store verification status and timestamps; keep contact values in the restricted identity store.
- **participant_account_events:** activation, successful/failed login, password reset, recovery, lock/unlock, and account disable events with timestamps and security-safe metadata. Do not log passwords, one-time codes, bearer tokens, or full authentication secrets.

Authentication should use a maintained identity service where available. If the existing backend's custom authentication framework is extended, participant authentication must be a distinct role and flow from researcher/admin authentication. Store only a modern salted password hash (prefer Argon2id; never plaintext or reversible encryption), rate-limit login/activation/recovery attempts, expire one-time codes, use HTTPS, issue short-lived revocable sessions, and provide a secure password-reset process. A participant ID alone must never grant access.

Do not use the current 12-hour field-mode participant token as the long-term login mechanism. That token is presently issued when an authenticated researcher creates a field participant record; it is not a self-service participant login/recovery system. Add a separate participant activation/login/profile flow, and preserve the researcher and admin login flows.

**Expected registration and return journey:**

1. Accept either self-service or authorised staff-assisted registration; record the route and verification provenance.
2. Check whether the person already has an ANHI account using the approved duplicate-resolution process. Do not auto-merge people solely because names, phone numbers, or dates of birth match.
3. Create or link one participant record and one participant account. Generate the ANHI Participant ID and a single-use activation code where required.
4. Collect the shared health profile once, save it to that participant, and record applicable consent/protocol metadata before consented research activity.
5. The participant sets their own password or completes the approved OTP-based setup. Show/print the ANHI Participant ID and explain how to keep it private.
6. On a later visit, the participant signs in with the ANHI Participant ID and password or verified OTP. Load the saved shared profile and current Stroke/Cognitive pathway and follow-up status.
7. Let the participant review and update profile details when they change. Do not force a complete profile re-entry. Record profile changes as new versions; retain the version used for each assessment visit.
8. Ask only for information that is genuinely new for the current visit, including visit-specific measurements and the Stroke and/or Cognitive Health modules due.

The sign-in session must be tied to the authenticated account and participant_id on the server. Never trust a participant_id sent by the browser as proof of access. Participants can access only their own profile, visits, follow-up schedule, and permitted results. Researcher access remains role-based and separately audited.

### Shared profile persistence and history

Use **participant_profile_versions** to preserve shared profile history. Suggested fields: profile_version_id, participant_id, profile_schema_version, effective_from, effective_to, profile_data (or approved typed profile fields), updated_by_role, update_reason, and created_at. Enforce one current version per participant. The visit should reference the profile_version_id that was current when the visit was recorded.

The saved shared profile should include only approved profile fields needed by ANHI, such as the existing shared demographic and health-context questions. Direct contact and identity details must stay in the restricted identity store, not inside profile_data. A profile update creates a new version; it must not overwrite the historical profile snapshot used to interpret an earlier assessment.

### Stroke and Cognitive pathway enrolment

Use **participant_pathway_enrolments** with pathway_enrolment_id, participant_id, optional membership_id, pathway_code (`stroke` or `cognitive`), enrolment_date, eligibility_status, protocol_version, participation_status, status_effective_date, and source. Enforce one active enrolment per participant, pathway, and programme/cohort scope. The pathway record is the parent for that pathway's follow-up schedule.

A participant may have stroke only, cognitive only, or both. The shared profile is collected once and is linked to both. Each pathway has its own baseline and follow-up history, so enrolling in Cognitive Health later does not require a duplicate participant or a new account.

### B1. cohorts and participant_cohort_memberships

Use a cohort table because a participant may be enrolled in more than one approved ANHI study or sub-study. Do not create a duplicate participant simply because the person joins another cohort.

**cohorts** should contain cohort_id, cohort_code, cohort_name, protocol_version, eligibility_definition, recruitment_start/end dates, and status.

**participant_cohort_memberships** should contain membership_id, participant_id, cohort_id, enrolment_date, eligibility_status, eligibility_rule_version, participation_status, status_effective_date, and source_cohort_reference.

The participant remains one person in participants. Cohort membership records describe which study datasets the person belongs to. participation_status should use a controlled list such as enrolled, active, completed, withdrawn, lost_to_follow_up, or deceased. Pathway follow-up schedules are linked to participant_pathway_enrolments; each pathway enrolment may reference the relevant cohort membership. This keeps study participation status separate from Stroke/Cognitive follow-up.

### B2. participant_consents

Consent is an auditable series of events, not a single checkbox that is overwritten.

Each row should contain consent_id, participant_id, cohort_id or membership_id, consent_type (initial, re-consent, amendment, or withdrawal), consent_version, protocol_version, consent_date, consent_decision, approved data-use scopes, follow-up permission, data-sharing permission, withdrawal_effective_date where applicable, staff/witness code, and a restricted document reference.

The signed consent document and any direct identifiers remain in the separately secured document/linkage store. The analytical tables should retain only the coded consent metadata needed to establish which activities and data uses are permitted. A withdrawal must create a new consent event and update the relevant cohort membership/follow-up status; it must not silently erase the historical consent trail.

### C. visits

One row for each actual assessment encounter. The visit is the shared container for one or both pathway modules completed on that date.

| Field | Purpose |
|---|---|
| visit_id | Unique UUID primary key |
| participant_id | Foreign key to participants |
| membership_id | Optional or required cohort-membership link for a research visit; required when the visit belongs to a defined cohort |
| visit_sequence | Sequence of actual encounters for that participant, such as 1, 2, 3 |
| profile_version_id | Shared profile version in effect for this encounter |
| visit_date | Actual date the assessment took place |
| age_at_visit_years / age_precision | Age on the visit date where the date of birth is not held in the restricted identity store; record whether exact or estimated |
| encounter_note | Optional short structured purpose/context; pathway assessment type is stored in visit_pathways |
| site_id | Site where this visit occurred; supports transfer between sites |
| assessor_code | Coded staff identifier |
| visit_completion_status | Draft, submitted, or locked data-entry state |
| source_record_reference | Optional reference to the original paper or legacy record |
| created_at / submitted_at | Audit timestamps |

Recommended constraints:

- Every visit must reference exactly one existing participant.
- visit_id is unique.
- visit_sequence is unique within a participant.
- Baseline status is tracked per pathway in visit_pathways, not globally on visits or participants. Enforce at most one baseline visit_pathways row per pathway_enrolment_id, unless a documented protocol exception is approved.
- visit_date is the actual assessment date. It must not be populated with a planned date or data-entry date.
- A participant can have many follow-up and unscheduled visits.

A missed appointment is not an assessment visit and must not create a completed visit record with fabricated clinical measurements.

### D. visit_pathways and follow_up_schedule

**visit_pathways** records which pathway modules were actually completed during an encounter. Each row should contain visit_pathway_id, visit_id, pathway_enrolment_id, pathway_code (stroke or cognitive), pathway_assessment_type (baseline, follow_up, or unscheduled), pathway_completion_status, and completion timestamp.

A single physical visit may have two rows in visit_pathways if both Stroke and Cognitive Health are assessed. The same visit_id is shared; the module status and assessment type remain separately recorded. Enforce one row per visit_id and pathway_enrolment_id, and ensure pathway_code matches the referenced enrolment. A visit must not be marked as a completed Stroke follow-up merely because the Cognitive module was completed, or vice versa. Enforce at most one baseline visit_pathways row per pathway_enrolment_id unless a documented protocol exception is approved.

Tracks the planned follow-up cycle separately for each pathway, including missed visits where no assessment record exists.

| Field | Purpose |
|---|---|
| follow_up_id | Unique primary key |
| pathway_enrolment_id | Stroke or Cognitive pathway enrolment being followed |
| follow_up_sequence | Planned follow-up sequence within that pathway enrolment |
| planned_due_date | Expected date or window for follow-up |
| contact_date | Date follow-up contact or attempt occurred |
| follow_up_status | scheduled, completed, missed, withdrawn, lost_to_follow_up, deceased, or rescheduled |
| completed_visit_id | Nullable link to the encounter when this pathway assessment was completed; must have a matching visit_pathways row |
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

The participant's registry_status describes the registry-level record. Each pathway enrolment's participation_status describes participation in Stroke or Cognitive Health. Cohort membership records describe study participation. Each pathway's follow_up_schedule preserves its own planned follow-up history. These concepts must not be collapsed into one field.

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


### N. participant_source_links

Use a dedicated mapping table when importing old datasets or merging approved research sources. Each row should contain participant_source_link_id, participant_id, source_dataset_code, source_participant_reference, source_cohort_reference, mapping_status, and verified_by/verified_at.

Enforce uniqueness for source_dataset_code plus source_participant_reference. This prevents the same source person from being imported repeatedly as separate ANHI participants and allows several legacy source identifiers to point to one ANHI participant after a documented identity-resolution process. Keep source identifiers out of model features and public interfaces.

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

## 9. Implementation sequence and current API work

The first additive schema migration is present in `supabase/migrations/20261226_anhi_longitudinal_participant_registry.sql`. It creates 31 protected ANHI tables, including participant accounts, one-time verification and recovery fields, revocable participant sessions, shared profile versions, pathway enrolments, visits, pathway-specific follow-up, and core clinical/research child tables.

A separate participant API has now been added to `main.py`. Its main routes are:

| Route | Purpose |
|---|---|
| `POST /participants/register/self` | Start self-registration and send an email verification code |
| `POST /participants/register/self/verify` | Verify email and create a pending participant account |
| `POST /research/participants/accounts` | Staff-assisted registration with required duplicate-check attestation; returns a one-time activation code to the authorised researcher |
| `POST /participants/activate` | Activate account and create the participant's Argon2id password |
| `POST /participants/login` | Sign in using ANHI Participant ID and password |
| `POST /participants/logout` | Revoke the current participant session |
| `GET /participants/me` | Retrieve account summary, saved profile, and pathway/follow-up status |
| `GET /participants/profile`, `PUT /participants/profile` | Retrieve or version the shared profile |
| `GET /participants/pathways`, `GET /participants/visits` | Retrieve the participant's own pathway and visit history |
| `POST /participants/contact/email/request`, `POST /participants/contact/email/verify` | Add and verify a recovery email after account activation |
| `POST /participants/recovery/request`, `POST /participants/recovery/confirm` | Email-based password recovery |
| `POST /research/participants/{participant_id}/credential-code` | Authorised identity-checked staff activation/password-recovery code issue |
| `POST /participants/recovery/staff-confirm` | Complete staff-assisted recovery without requiring personal email |
| `POST /research/participants/{participant_id}/enrol-pathway` | Enrol in Stroke or Cognitive pathway after configured protocol/consent checks |
| `POST /research/pathways/{pathway_enrolment_id}/follow-ups` | Schedule a pathway-specific follow-up |

Self-registration currently uses email OTP. Staff-assisted registration supports in-person activation-code handover. Staff may provide an existing ANHI Participant ID or legacy field-mode research ID; legacy IDs are linked through `participant_source_links` rather than counted as a new person. A phone/SMS delivery integration has not yet been added. Staff-assisted creation and pathway enrolment are restricted to authorised researchers; pathway enrolment requires the backend research protocol gate and documented consent/follow-up permission.

Participant passwords are Argon2id hashes. Contact email values are encrypted using AES-GCM before storage; duplicate lookup uses a keyed HMAC. Participant sessions are eight-hour signed tokens, with only a keyed hash of the token identifier stored in the database. Logout and password recovery revoke active sessions. Password reset, verification, and activation codes are one-time and expire.

### Required backend environment configuration

Before enabling the participant flows in Render, configure:
- `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY`
- `AUTH_SECRET` (at least 32 characters)
- `PARTICIPANT_CONTACT_ENCRYPTION_KEY` (at least 32 characters; keep stable and back it up securely for recovery of encrypted contacts)
- Existing SMTP settings (`SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_APP_PASSWORD`, `SMTP_FROM`) for email verification and recovery
- Existing approved research protocol/ethics environment variables before staff research registration, pathway enrolment, or follow-up scheduling

The encryption key must not be committed to GitHub, placed in frontend code, or shared in chat. Rotation needs a planned re-encryption procedure; changing the key without re-encrypting stored contact data will make those records unreadable.

### Validation completed

- The database migration applied successfully to an isolated PostgreSQL 16 test service.
- The participant API compiled successfully and its unit tests passed, including Argon2id hashing, contact encryption round-trip, identifier validation, PII exclusion from shared profiles, session token hashing, and participant/account binding.
- CI definitions are `.github/workflows/validate-anhi-longitudinal-schema.yml` and `.github/workflows/validate-anhi-participant-api.yml`.

### Remaining implementation sequence

1. Complete the database CI rerun covering the unique verified-email constraint and full relationship smoke test.
2. Review API security edge cases and confirm participant email/activation/recovery email delivery in a controlled test environment.
3. Apply the migration to the intended Supabase environment only after review, verified backup, and explicit release approval.
4. Add visit-creation and visit-submission endpoints, pathway follow-up status updates, clinical result retrieval, and staff/admin workflow endpoints.
5. Connect the frontend self-registration, staff-assisted registration, activation, login, saved-profile, recovery, and Stroke/Cognitive follow-up journeys.
6. Add browser-level tests and end-to-end security tests, including cross-account access denial, duplicate registration races, expired/replayed codes, and session revocation.
7. Import a small, de-identified pilot extract and reconcile unique participant counts, visit counts, missingness, and clinical outcomes.
8. Confirm participant-level split assignment and leakage checks before model training or validation.
9. Complete security, backup/restore, access-control, and user-acceptance tests before production use.

## 10. Design decisions to carry forward

The following are the recommended fixed design decisions:

- One persistent participant record and one participant account per person.
- Support both self-service and authorised staff-assisted registration through one shared participant-account service.
- Generate an ANHI Participant ID plus a separate password/OTP-based authentication factor; the ID alone never grants access.
- Save the shared profile once, load it at return login, and version genuine profile changes.
- One unique visit record per actual assessment encounter, with one or both pathway modules linked to it.
- Baseline, follow-up, and unscheduled are tracked for each pathway module within a visit.
- Stroke and Cognitive Health have separate follow-up tracks; a combined encounter can satisfy both when both pathway modules are completed.
- Planned/missed follow-ups are tracked separately from completed assessment visits.
- Clinical variables and test results are linked to the visit on which they were measured.
- Clinical diagnoses and outcomes are distinct from screening results and model predictions.
- Repeated measurements are stored as repeated child records, not overwritten.
- The identity key is held separately from coded research data.
- Machine-learning partitions are assigned once per participant per dataset release.
- Existing public anonymous assessment logging remains separate and unchanged.

## 11. Current implementation boundary and required next work

The new participant API coexists with the existing researcher/admin authentication and the legacy researcher-created field-participant flow. The legacy flow still issues its short-lived field token for compatibility; it is not the login system for these new participant accounts.

Implemented in this branch:
- Additive 31-table Supabase migration, including revocable participant sessions and contact verification/reset fields.
- Self-registration using email OTP, plus staff-assisted registration with a secure one-time activation-code handover.
- Argon2id activation/password setup and participant ID/password login.
- Email contact verification, email recovery, and identity-checked staff-assisted activation/password-recovery code issuance for participants without personal email access.
- Session-bound participant endpoints for profile, pathway/follow-up summary, visit history, and logout.
- Researcher-only pathway enrolment and follow-up scheduling routes with protocol/consent gates.
- Security unit tests and isolated PostgreSQL smoke tests.

Not yet implemented or released:
- The migration has not been applied to production Supabase.
- Backend deployment and Render environment-secret configuration have not been completed.
- The public frontend is not yet connected to the new account routes.
- Phone/SMS verification, visit creation/submission, follow-up completion/missed-status updates, clinical result retrieval, and browser/end-to-end testing remain future work.
- No existing public assessment or historical researcher data has been altered, and no model has been retrained or replaced.

The new self-registration account alone is not research consent or pathway enrolment. Longitudinal follow-up begins only after the configured protocol and consent requirements are met and an authorised researcher enrols the participant in the relevant Stroke and/or Cognitive pathway.

