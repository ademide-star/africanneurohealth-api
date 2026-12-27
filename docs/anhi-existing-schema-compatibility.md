# ANHI compatibility with the existing Supabase schema

## Decision

ANHI continues to use the existing `AFRICAN-NEURO-HEALTH` Supabase project and its existing public schema. The longitudinal participant registry and visit tables are additive. They do not replace the existing Stroke model tables, Cognitive model tables, public assessment store, research records, or participant identity table.

## Migration order

1. Review and back up the existing Supabase project.
2. Review and apply `20261226_anhi_longitudinal_participant_registry.sql` only after the required environment and access controls have been confirmed.
3. Run `20261227_anhi_existing_schema_compatibility.sql`. It checks the expected legacy tables and columns and fails with a clear error if the schema is not compatible.
4. Run the backend migration smoke tests and API tests before enabling collection.

The compatibility preflight does not insert, update, or delete records. Its only persistent changes are comments on the new ANHI source-link table and its columns.

## How old and new records relate

- Existing records stay in their original tables.
- `neurohealth_research_records.research_id` remains the legacy source identifier.
- `anhi_participants.participant_id` is the canonical identifier for new longitudinal visits.
- `anhi_participant_source_links` maps a verified legacy source reference to one canonical ANHI participant.
- New repeat visits are stored in `anhi_visits` and pathway-specific visit tables. They are not written back into legacy prediction tables.
- Existing prediction outputs remain distinct from adjudicated clinical outcomes.

## Important historical-data rule

Do not bulk-create one ANHI participant for every row in `neurohealth_research_records`. A research record can represent an assessment or model event rather than a distinct person. Link historical records only after confirming the person-level relationship using the legacy participant identity and approved source documentation. The current staff-assisted API only accepts a legacy row explicitly marked `assessment_type = participant_registration`; other historical records require a separately reviewed mapping process.

## Preserved boundaries

This compatibility change does not:
- drop or rename any legacy table or column;
- rewrite existing Stroke or Cognitive predictions;
- move old rows into the new visit tables automatically;
- change model files, model versions, or prediction logic;
- apply a migration to Supabase, deploy the API, or modify production records.

## Release gate

Before applying either migration to the live project, confirm a current backup, inspect the actual schema against the preflight, review RLS and service-role access, and test the migration against a disposable database snapshot. Historical participant mapping must be reviewed separately before any bulk linkage is attempted.
