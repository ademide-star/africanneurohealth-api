-- ANHI compatibility preflight for the existing single Supabase project.
-- Run AFTER 20261226_anhi_longitudinal_participant_registry.sql.
--
-- Purpose:
--   1. Fail early if the legacy ANHI/ANHRL tables or required columns differ
--      from the schema expected by the participant-linking API.
--   2. Document the source-link bridge without rewriting legacy records.
--
-- This migration does NOT insert, update, or delete data. It does NOT alter
-- the legacy Stroke, Cognitive, survey, identity, or research tables.

begin;

do $$
declare
    requirement record;
begin
    -- Legacy tables that remain authoritative for their existing records.
    if to_regclass('public.neurohealth_research_records') is null then
        raise exception
            'ANHI compatibility check failed: public.neurohealth_research_records is missing.';
    end if;

    if to_regclass('public.neurohealth_participant_identity') is null then
        raise exception
            'ANHI compatibility check failed: public.neurohealth_participant_identity is missing.';
    end if;

    if to_regclass('public.neurohealth_public_assessments') is null then
        raise exception
            'ANHI compatibility check failed: public.neurohealth_public_assessments is missing.';
    end if;

    -- Required columns used by the legacy bridge and existing assessment store.
    for requirement in
        select *
        from (values
            ('neurohealth_research_records', 'research_id'),
            ('neurohealth_research_records', 'assessment_type'),
            ('neurohealth_participant_identity', 'research_id'),
            ('neurohealth_public_assessments', 'assessment_type'),
            ('neurohealth_public_assessments', 'data_json'),
            ('anhi_participant_source_links', 'participant_id'),
            ('anhi_participant_source_links', 'source_dataset_code'),
            ('anhi_participant_source_links', 'source_participant_reference'),
            ('anhi_participant_source_links', 'mapping_status'),
            ('anhi_participants', 'participant_id'),
            ('anhi_participants', 'participant_code')
        ) as required_columns(table_name, column_name)
    loop
        if not exists (
            select 1
            from information_schema.columns c
            where c.table_schema = 'public'
              and c.table_name = requirement.table_name
              and c.column_name = requirement.column_name
        ) then
            raise exception
                'ANHI compatibility check failed: required column public.%.% is missing.',
                requirement.table_name, requirement.column_name;
        end if;
    end loop;
end
$$;

comment on table public.anhi_participant_source_links is
    'Bridge from one canonical ANHI participant to a verified source-system participant reference. Legacy source rows remain in their original tables; never copy or reinterpret every assessment row as a new person.';

comment on column public.anhi_participant_source_links.source_dataset_code is
    'Stable source table/dataset identifier, for example neurohealth_research_records.';

comment on column public.anhi_participant_source_links.source_participant_reference is
    'Exact source-system participant key. For the legacy research-record source this is research_id; it is not a new ANHI participant ID.';

comment on column public.anhi_participant_source_links.mapping_status is
    'Mappings must be verified by an authorised staff member before being treated as a confirmed participant linkage.';

commit;
