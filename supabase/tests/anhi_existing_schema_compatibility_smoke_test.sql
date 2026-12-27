-- Verify the compatibility migration leaves seeded legacy records untouched.
do $$
declare
    research_count integer;
    identity_count integer;
    assessment_count integer;
begin
    select count(*) into research_count
    from public.neurohealth_research_records
    where research_id = 'ANH-LEGACY-SMOKE-001'
      and assessment_type = 'participant_registration';

    select count(*) into identity_count
    from public.neurohealth_participant_identity
    where research_id = 'ANH-LEGACY-SMOKE-001';

    select count(*) into assessment_count
    from public.neurohealth_public_assessments
    where assessment_type = 'stroke_predictions';

    if research_count <> 1 or identity_count <> 1 or assessment_count <> 1 then
        raise exception
            'Legacy compatibility smoke test failed: seeded legacy records were not preserved.';
    end if;

    if to_regclass('public.anhi_participant_source_links') is null then
        raise exception
            'Legacy compatibility smoke test failed: ANHI source-link table is missing.';
    end if;
end
$$;
