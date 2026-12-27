-- Ephemeral database smoke test for the ANHI longitudinal registry migration.
-- Executed only against the disposable PostgreSQL service in GitHub Actions.
\set ON_ERROR_STOP on

do $security$
declare
    protected_count integer;
    table_name text;
    privilege_name text;
    protected_tables text[] := array[
        'anhi_sites', 'anhi_cohorts', 'anhi_participants',
        'anhi_participant_cohort_memberships', 'anhi_participant_consents',
        'anhi_participant_registration_requests', 'anhi_participant_contacts',
        'anhi_participant_accounts', 'anhi_participant_account_events',
        'anhi_participant_sessions', 'anhi_participant_profile_versions',
        'anhi_pathway_enrolments', 'anhi_visits', 'anhi_visit_pathways',
        'anhi_visit_assessment_payloads', 'anhi_follow_up_schedule',
        'anhi_follow_up_attempts', 'anhi_blood_pressure_measurements',
        'anhi_glucose_measurements', 'anhi_vascular_risk_observations',
        'anhi_cognitive_test_records', 'anhi_cognitive_domain_scores',
        'anhi_functional_assessments', 'anhi_functional_domain_scores',
        'anhi_caregiver_reports', 'anhi_clinical_outcomes', 'anhi_referrals',
        'anhi_model_predictions', 'anhi_dataset_releases',
        'anhi_ml_dataset_assignments', 'anhi_participant_source_links',
        'anhi_audit_events'
    ];
begin
    select count(*) into protected_count
    from pg_class c
    join pg_namespace n on n.oid = c.relnamespace
    where n.nspname = 'public'
      and c.relkind = 'r'
      and c.relname = any(protected_tables)
      and c.relrowsecurity;

    if protected_count <> cardinality(protected_tables) then
        raise exception 'Expected all % ANHI tables with RLS enabled, found %',
            cardinality(protected_tables), protected_count;
    end if;

    foreach table_name in array protected_tables loop
        foreach privilege_name in array array['SELECT', 'INSERT', 'UPDATE', 'DELETE'] loop
            if has_table_privilege('anon', format('public.%I', table_name), privilege_name) then
                raise exception 'anon unexpectedly has % privilege on public.%',
                    privilege_name, table_name;
            end if;
            if has_table_privilege('authenticated', format('public.%I', table_name), privilege_name) then
                raise exception 'authenticated unexpectedly has % privilege on public.%',
                    privilege_name, table_name;
            end if;
        end loop;
    end loop;

    foreach privilege_name in array array['SELECT', 'INSERT', 'UPDATE', 'DELETE'] loop
        if not has_table_privilege('service_role', 'public.anhi_participants', privilege_name) then
            raise exception 'service_role is missing % access to participant records',
                privilege_name;
        end if;
    end loop;
end $security$;

begin;

insert into public.anhi_sites (site_code, site_name, country_code)
values ('TEST-SITE', 'ANHI Disposable Test Site', 'NG')
returning site_id as test_site_id \gset

insert into public.anhi_cohorts (cohort_code, cohort_name, protocol_version)
values ('TEST-COHORT', 'ANHI Disposable Test Cohort', 'smoke-test-only')
returning cohort_id as test_cohort_id \gset

insert into public.anhi_participants (
    participant_code, enrolment_site_id, age_at_enrolment, age_precision
) values (
    'ANH-TEST-0001', :'test_site_id', 45, 'estimated'
)
returning participant_id as test_participant_id \gset

insert into public.anhi_participant_cohort_memberships (
    participant_id, cohort_id, eligibility_status, participation_status
) values (
    :'test_participant_id', :'test_cohort_id', 'eligible', 'active'
)
returning membership_id as test_membership_id \gset

insert into public.anhi_participant_accounts (
    participant_id, account_status, registration_method,
    registered_by_staff_code, verification_status,
    password_hash, password_hash_algorithm, activated_at
) values (
    :'test_participant_id', 'active', 'staff_assisted',
    'TEST-STAFF', 'verified',
    '$argon2id$v=19$m=65536,t=3,p=1$test-salt$test-hash',
    'argon2id', now()
)
returning account_id as test_account_id \gset

insert into public.anhi_participant_account_events (
    account_id, event_type, source_role
) values (:'test_account_id', 'activation_succeeded', 'participant');

insert into public.anhi_participant_sessions (
    account_id, token_jti_hash, expires_at
) values (
    :'test_account_id', 'test-session-jti-hash', now() + interval '8 hours'
);

insert into public.anhi_participant_contacts (
    participant_id, contact_type, encrypted_contact_value,
    contact_lookup_hmac, verification_status, is_primary, verified_at
) values (
    :'test_participant_id', 'email', decode('01020304', 'hex'),
    'test-hmac-fingerprint', 'verified', true, now()
);

insert into public.anhi_participant_profile_versions (
    participant_id, profile_schema_version, profile_data, updated_by_role
) values (
    :'test_participant_id', '1.0',
    '{"nutrition_completed":true,"stress_completed":true}'::jsonb,
    'participant'
)
returning profile_version_id as test_profile_version_id \gset

insert into public.anhi_pathway_enrolments (
    participant_id, membership_id, pathway_code,
    eligibility_status, participation_status, enrolment_source
) values (
    :'test_participant_id', :'test_membership_id', 'stroke',
    'eligible', 'active', 'staff_assisted'
)
returning pathway_enrolment_id as test_stroke_enrolment_id \gset

insert into public.anhi_pathway_enrolments (
    participant_id, membership_id, pathway_code,
    eligibility_status, participation_status, enrolment_source
) values (
    :'test_participant_id', :'test_membership_id', 'cognitive',
    'eligible', 'active', 'staff_assisted'
)
returning pathway_enrolment_id as test_cognitive_enrolment_id \gset

insert into public.anhi_visits (
    participant_id, membership_id, visit_sequence, profile_version_id,
    visit_date, site_id, visit_completion_status, submitted_at
) values (
    :'test_participant_id', :'test_membership_id', 1,
    :'test_profile_version_id', current_date, :'test_site_id', 'submitted', now()
)
returning visit_id as test_baseline_visit_id \gset


insert into public.anhi_visit_pathways (
    visit_id, participant_id, pathway_enrolment_id, pathway_code,
    pathway_assessment_type, pathway_completion_status, completed_at
) values
(
    :'test_baseline_visit_id', :'test_participant_id',
    :'test_stroke_enrolment_id', 'stroke', 'baseline', 'submitted', now()
),
(
    :'test_baseline_visit_id', :'test_participant_id',
    :'test_cognitive_enrolment_id', 'cognitive', 'baseline', 'submitted', now()
);

insert into public.anhi_visit_assessment_payloads (
    visit_id, pathway_code, payload_schema_version, assessment_data, recorded_by_role
) values (
    :'test_baseline_visit_id', 'stroke', '1.0',
    '{"risk_level":"moderate","salt_frequency":"daily"}'::jsonb, 'researcher'
);

insert into public.anhi_visits (
    participant_id, membership_id, visit_sequence, profile_version_id,
    visit_date, site_id, visit_completion_status, submitted_at
) values (
    :'test_participant_id', :'test_membership_id', 2,
    :'test_profile_version_id', current_date + 90, :'test_site_id', 'submitted', now()
)
returning visit_id as test_followup_visit_id \gset

insert into public.anhi_visit_pathways (
    visit_id, participant_id, pathway_enrolment_id, pathway_code,
    pathway_assessment_type, pathway_completion_status, completed_at
) values (
    :'test_followup_visit_id', :'test_participant_id',
    :'test_stroke_enrolment_id', 'stroke', 'follow_up', 'submitted', now()
)
returning visit_pathway_id as test_stroke_followup_pathway_id \gset

insert into public.anhi_visit_pathways (
    visit_id, participant_id, pathway_enrolment_id, pathway_code,
    pathway_assessment_type, pathway_completion_status, completed_at
) values (
    :'test_followup_visit_id', :'test_participant_id',
    :'test_cognitive_enrolment_id', 'cognitive', 'follow_up', 'submitted', now()
)
returning visit_pathway_id as test_cognitive_followup_pathway_id \gset

insert into public.anhi_follow_up_schedule (
    pathway_enrolment_id, follow_up_sequence, planned_due_date,
    follow_up_status, completed_visit_pathway_id
) values (
    :'test_stroke_enrolment_id', 1, current_date + 90,
    'completed', :'test_stroke_followup_pathway_id'
);

insert into public.anhi_follow_up_schedule (
    pathway_enrolment_id, follow_up_sequence, planned_due_date,
    follow_up_status, completed_visit_pathway_id
) values (
    :'test_cognitive_enrolment_id', 1, current_date + 90,
    'completed', :'test_cognitive_followup_pathway_id'
);

insert into public.anhi_follow_up_schedule (
    pathway_enrolment_id, follow_up_sequence, planned_due_date,
    follow_up_status
) values (
    :'test_stroke_enrolment_id', 2, current_date + 180, 'missed'
);

insert into public.anhi_blood_pressure_measurements (
    visit_id, reading_number, systolic_mmhg, diastolic_mmhg
) values (:'test_baseline_visit_id', 1, 128, 82);

insert into public.anhi_glucose_measurements (
    visit_id, test_type, result_value, result_unit
) values (:'test_baseline_visit_id', 'fasting', 5.4, 'mmol/L');

insert into public.anhi_cognitive_test_records (
    visit_id, instrument_code, instrument_version, respondent_type,
    total_score, maximum_score, completion_status
) values (
    :'test_baseline_visit_id', 'MMSE', 'test-version-1',
    'participant', 27, 30, 'complete'
)
returning cognitive_test_id as test_cognitive_test_id \gset

insert into public.anhi_cognitive_domain_scores (
    cognitive_test_id, domain_code, raw_score, maximum_score
) values (:'test_cognitive_test_id', 'orientation', 9, 10);

insert into public.anhi_functional_assessments (
    visit_id, instrument_code, instrument_version, respondent_type,
    total_score, maximum_score, completion_status
) values (
    :'test_baseline_visit_id', 'ADL', 'test-version-1',
    'participant', 5, 6, 'complete'
)
returning functional_assessment_id as test_functional_assessment_id \gset

insert into public.anhi_functional_domain_scores (
    functional_assessment_id, domain_code, raw_score, maximum_score
) values (:'test_functional_assessment_id', 'bathing', 1, 1);

insert into public.anhi_caregiver_reports (
    visit_id, respondent_code, change_since_previous_visit, change_direction
) values (
    :'test_followup_visit_id', 'TEST-CAREGIVER-1', 'yes', 'unchanged'
);

insert into public.anhi_clinical_outcomes (
    participant_id, visit_id, outcome_date, outcome_type,
    diagnosis_or_event_label, confirmation_status, confirmation_date
) values (
    :'test_participant_id', :'test_baseline_visit_id', current_date,
    'diagnosis', 'Test clinical outcome', 'confirmed', current_date
);

insert into public.anhi_referrals (
    participant_id, source_visit_id, referral_date, referral_reason_code
) values (
    :'test_participant_id', :'test_baseline_visit_id', current_date, 'test_reason'
);

insert into public.anhi_model_predictions (
    participant_id, source_visit_id, model_name, model_version,
    target_definition, input_schema_version, predicted_value
) values (
    :'test_participant_id', :'test_baseline_visit_id',
    'test-model', '0.0.1', 'test-target', '1.0', 0.25
);

insert into public.anhi_dataset_releases (
    release_code, outcome_definition, feature_schema_version, split_method, random_seed
) values (
    'TEST-RELEASE', 'Test outcome', '1.0', 'GroupShuffleSplit', 42
)
returning dataset_release_id as test_dataset_release_id \gset

insert into public.anhi_ml_dataset_assignments (
    dataset_release_id, participant_id, split_name, assignment_method, random_seed
) values (
    :'test_dataset_release_id', :'test_participant_id', 'train', 'GroupShuffleSplit', 42
);

insert into public.anhi_participant_source_links (
    participant_id, source_dataset_code, source_participant_reference,
    mapping_status, verified_by_staff_code, verified_at
) values (
    :'test_participant_id', 'TEST-SOURCE', 'SOURCE-PERSON-0001',
    'verified', 'TEST-STAFF', now()
);

insert into public.anhi_audit_events (
    entity_table, entity_id, action, actor_role, actor_code
) values (
    'anhi_visits', :'test_baseline_visit_id', 'insert', 'researcher', 'TEST-STAFF'
);

insert into public.anhi_participants (
    participant_code, enrolment_site_id, age_at_enrolment, age_precision
) values (
    'ANH-TEST-0002', :'test_site_id', 52, 'estimated'
)
returning participant_id as test_other_participant_id \gset

-- A verified primary email fingerprint cannot be attached to two ANHI accounts.
do $anhi$
begin
    begin
        insert into public.anhi_participant_contacts (
            participant_id, contact_type, encrypted_contact_value,
            contact_lookup_hmac, verification_status, is_primary, verified_at
        ) values (
            (select participant_id from public.anhi_participants where participant_code = 'ANH-TEST-0002'), 'email', decode('05060708', 'hex'),
            'test-hmac-fingerprint', 'verified', true, now()
        );
        raise exception 'Duplicate verified primary email was incorrectly accepted';
    exception when unique_violation then
        null;
    end;
end $anhi$;

-- The same person must not receive a second account.
do $$
begin
    begin
        insert into public.anhi_participant_accounts (
            participant_id, registration_method, registered_by_staff_code
        ) values (
            (select participant_id from public.anhi_participants
             where participant_code = 'ANH-TEST-0001'),
            'staff_assisted', 'TEST-STAFF'
        );
        raise exception 'Duplicate participant account was incorrectly accepted';
    exception when unique_violation then
        null;
    end;
end $$;

-- A participant must not be assigned to multiple partitions in one release.
do $$
begin
    begin
        insert into public.anhi_ml_dataset_assignments (
            dataset_release_id, participant_id, split_name, assignment_method
        ) values (
            (select dataset_release_id from public.anhi_dataset_releases
             where release_code = 'TEST-RELEASE'),
            (select participant_id from public.anhi_participants
             where participant_code = 'ANH-TEST-0001'),
            'test', 'negative-test'
        );
        raise exception 'Duplicate participant split assignment was incorrectly accepted';
    exception when unique_violation then
        null;
    end;
end $$;


-- Refused or withdrawn consent must never carry affirmative permissions.
do $$
begin
    begin
        insert into public.anhi_participant_consents (
            participant_id, consent_type, consent_version, consent_date,
            consent_decision, follow_up_permission
        ) values (
            (select participant_id from public.anhi_participants
             where participant_code = 'ANH-TEST-0001'),
            'initial', 'test-v1', current_date, 'refused', true
        );
        raise exception 'Refused consent with follow-up permission was incorrectly accepted';
    exception when check_violation then
        null;
    end;
end $$;

-- A verified source link must record who verified it and when.
do $$
begin
    begin
        insert into public.anhi_participant_source_links (
            participant_id, source_dataset_code, source_participant_reference,
            mapping_status
        ) values (
            (select participant_id from public.anhi_participants
             where participant_code = 'ANH-TEST-0001'),
            'TEST-SOURCE', 'SOURCE-PERSON-MISSING-VERIFIER', 'verified'
        );
        raise exception 'Verified source link without verifier metadata was accepted';
    exception when check_violation then
        null;
    end;
end $$;

-- Create an unscheduled visit with a Stroke pathway only.
insert into public.anhi_visits (
    participant_id, membership_id, visit_sequence, profile_version_id,
    visit_date, site_id, visit_completion_status, submitted_at
)
select p.participant_id, m.membership_id, 3, pv.profile_version_id,
       current_date + 180, :'test_site_id', 'submitted', now()
from public.anhi_participants p
join public.anhi_participant_cohort_memberships m
  on m.participant_id = p.participant_id
join public.anhi_participant_profile_versions pv
  on pv.participant_id = p.participant_id and pv.effective_to is null
where p.participant_code = 'ANH-TEST-0001';

insert into public.anhi_visit_pathways (
    visit_id, participant_id, pathway_enrolment_id, pathway_code,
    pathway_assessment_type, pathway_completion_status
)
select v.visit_id, v.participant_id, pe.pathway_enrolment_id,
       'stroke', 'unscheduled', 'submitted'
from public.anhi_visits v
join public.anhi_participants p on p.participant_id = v.participant_id
join public.anhi_pathway_enrolments pe
  on pe.participant_id = p.participant_id and pe.pathway_code = 'stroke'
where p.participant_code = 'ANH-TEST-0001' and v.visit_sequence = 3;

-- A Cognitive payload on a Stroke-only visit must fail the composite foreign key.
do $pathway$
begin
    begin
        insert into public.anhi_visit_assessment_payloads (
            visit_id, pathway_code, payload_schema_version,
            assessment_data, recorded_by_role
        )
        select v.visit_id, 'cognitive', '1.0', '{}'::jsonb, 'researcher'
        from public.anhi_visits v
        join public.anhi_participants p on p.participant_id = v.participant_id
        where p.participant_code = 'ANH-TEST-0001' and v.visit_sequence = 3;
        raise exception 'Payload without a matching visit pathway was accepted';
    exception when foreign_key_violation then
        null;
    end;
end $pathway$;

rollback;
