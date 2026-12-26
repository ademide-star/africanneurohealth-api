# ANHI Longitudinal Follow-up Foundation

## Scope

This is an additive foundation for the Africa-oriented African NeuroHealth Intelligence platform. It supports longitudinal follow-up of the same pseudonymous participant across repeated assessments and clinical events. This layer is for approved ANHRL research-cohort follow-up; it is not the operational patient-record system for routine healthcare. The future public and health-centre service will need its own clinical records, facility-scoped permissions and clinical-consent workflow, kept separate from research participation.

The current stroke prediction model and current cognitive prediction endpoint are not changed by this foundation. The new follow-up records are separate from both prediction endpoints.

## Participant and visit model

- The existing ANHRL `research_id` (ANH-...) remains the participant-level pseudonymous identifier.
- A participant may have one longitudinal enrolment.
- Each assessment encounter is stored as a separate visit with its own visit code and date.
- Events occurring between visits are stored separately and may optionally link to a specific visit.
- A participant is counted once; visits and events are counted as repeated records.
- Follow-up consent is documented outside the application under the approved protocol. The API stores the version/date confirmation, not a paper form, signature image or direct identifier.

## Supported visit fields

Visit type: baseline, follow_up, unscheduled.

Visit status: completed, partial, missed, rescheduled.

Modules: general, stroke, cognitive, caregiver.

Clinical review status: not_started, pending, reviewed, referral_made, urgent_referral.

The visit payload is JSONB for versioned assessment details. Direct identifiers, contact details and free-text narrative fields are removed by the API before storage. Dates and visit metadata are dedicated fields, not hidden inside the JSON payload.

## Event capture

The event table supports incident stroke, recurrent stroke, transient ischaemic attack, hospitalisation, mild cognitive impairment diagnosis, dementia syndrome diagnosis, other clinical diagnoses, medication changes, functional decline/improvement, death and other events.

Every event carries:
- event date;
- event source;
- verification status (self-reported, caregiver-reported, documented, clinician-verified or adjudicated);
- coded reviewer identifier for clinician-verified/adjudicated outcomes.

Model-generated predictions are not ground-truth outcomes. Verified clinical outcomes must be distinguished from participant/caregiver reports.

## API routes

- `POST /research/longitudinal/enrolments`
- `GET /research/longitudinal/enrolments`
- `PATCH /research/longitudinal/enrolments/{research_id}/status`
- `POST /research/longitudinal/visits`
- `POST /research/longitudinal/events`
- `GET /research/longitudinal/timeline/{research_id}`
- `GET /research/longitudinal/summary`

All routes require researcher or administrator authentication. Data collection also fails closed unless the existing server-side ethics, consent-version, protocol and site-permission checks are enabled.

## Follow-up cadence

The interval is configurable per participant (1–24 months). Six months is the initial default, not a universal clinical rule. The visit record can set the next due date. Missed, rescheduled, paused, withdrawn, completed, deceased and lost-to-follow-up statuses are kept distinct.

## Africa-wide design

Country, African subregion, state/province and study site are recorded independently. Nigerian geopolitical zone is retained only as an optional Nigeria-specific field. Language, instrument version and adaptation metadata should be stored with each cognitive assessment so that scores from different language versions are not assumed to be interchangeable.

## Model-development safeguards

1. Preserve the current stroke model while collecting longitudinal data.
2. Treat the existing cognitive model as a comparator until its label construction and independent performance are established.
3. Define future outcomes using clinician-adjudicated events, not the model's own predictions or the same test score used as its input.
4. For longitudinal model validation, split at participant level. All visits and events belonging to one participant must remain in the same split.
5. For future-progression models, define a prediction time point, prediction horizon, eligible population, event definition, censoring rules and competing events before modelling.
6. Report missed follow-up, withdrawals, deaths and loss to follow-up; do not silently exclude them.
7. Assess discrimination, calibration, clinical utility and performance across countries, languages, age, sex and education groups.

## Deployment sequence

1. Review this migration and API contract.
2. Apply the SQL migration in the intended Supabase project.
3. Deploy the matching API branch to a staging service.
4. Test enrolment, baseline, follow-up, events, access control and timeline retrieval using synthetic participants.
5. Integrate the researcher UI.
6. Pilot only after the approved protocol, consent process, local facility permissions, privacy review and any applicable medical-device/regulatory review are confirmed.

No production database migration or live deployment is performed by this branch.


## Public self-service return visits

The public pathway must recognise a returning individual as the same pseudonymous user when they return. The first public follow-up enrolment issues a random public code and a high-entropy private return token. The server stores only a keyed digest of the token. The individual can opt to remember the credential on their own device, or save the return code securely for access on another device. The public code alone is not sufficient to retrieve health information.

- \`POST /public/followup/enrol\`: creates a pseudonymous self-service profile after explicit acceptance of the versioned privacy notice.
- \`GET /public/followup/me\`: verifies the private return token and returns the minimal profile.
- \`POST /public/followup/visits\`: saves the first completed encounter as baseline and every later encounter on a different date as follow-up. Stroke and cognitive modules completed on the same date are grouped under one visit, with separate assessment records.
- \`GET /public/followup/timeline\`: returns that person's own screening history after token verification.
- \`POST /public/followup/withdraw\`: disables further self-service access by invalidating the token.

The raw return token is shown once and is never stored in the database. The public service does not require a name, email address or phone number. Cross-device continuity depends on the individual retaining the private return token. A future verified email/SMS recovery option can be added only after a secure provider and privacy workflow have been selected.

This public self-service history is separate from the professional clinical patient record and the restricted ANHRL research cohort. If an individual chooses to share a public screening summary with a health facility, the health facility creates or links its own clinical record under its own governance and consent requirements.

A returning encounter on a later date is automatically labelled \`follow_up\` by the server based on the participant's existing visit history. The individual does not need to decide whether they are baseline or follow-up. Multiple modules completed on the same day share one visit number and are stored as separate assessment records. Each module submission should include a stable client-generated UUID \`submission_id\` to make network retries idempotent; repeat attempts are numbered.

## Limits and safeguards

- The return token is a bearer credential. Users must be told to keep it private and not share it on shared devices.
- The client must offer an explicit "remember on this device" choice and a clear sign-out/remove-record option. Do not persist the token without the user's choice.
- Lost tokens cannot currently be recovered by name or public code. The user can start a new anonymous profile; this limitation must be explained until verified account recovery is implemented.
- The public API does not expose database access directly; requests pass through the backend and Supabase RLS remains enabled with service-role-only access.
- Before public release, add infrastructure-level rate limiting, abuse monitoring, security testing, retention/deletion workflows and privacy notice review.
