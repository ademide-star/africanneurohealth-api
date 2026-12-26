-- ANHI longitudinal follow-up foundation.
-- Apply this migration in Supabase before deploying the matching API branch.
-- Existing stroke and cognitive prediction tables/endpoints are not modified.

create table if not exists public.neurohealth_longitudinal_enrolments (
    id uuid primary key default gen_random_uuid(),
    research_id text not null unique,
    country text not null,
    african_subregion text,
    nigeria_geopolitical_zone text,
    state_province text,
    study_site text,
    follow_up_interval_months smallint not null default 6
        check (follow_up_interval_months between 1 and 24),
    follow_up_status text not null default 'active'
        check (follow_up_status in (
            'active', 'paused', 'withdrawn', 'completed',
            'lost_to_follow_up', 'deceased'
        )),
    followup_consent_confirmed boolean not null default false,
    followup_consent_version text,
    consent_documented_date date,
    consent_confirmed_by text,
    consent_confirmed_at timestamptz,
    enrolled_by text not null,
    status_updated_by text,
    status_updated_at timestamptz,
    next_followup_due_date date,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now(),
    constraint longitudinal_consent_details_check check (
        followup_consent_confirmed = false
        or (
            followup_consent_version is not null
            and consent_documented_date is not null
            and consent_confirmed_by is not null
            and consent_confirmed_at is not null
        )
    )
);

create table if not exists public.neurohealth_longitudinal_visits (
    id uuid primary key default gen_random_uuid(),
    visit_code text not null unique,
    research_id text not null
        references public.neurohealth_longitudinal_enrolments(research_id)
        on update cascade on delete restrict,
    visit_type text not null
        check (visit_type in ('baseline', 'follow_up', 'unscheduled')),
    visit_date date not null,
    visit_status text not null
        check (visit_status in ('completed', 'partial', 'missed', 'rescheduled')),
    modules_completed text[] not null default '{}',
    clinical_review_status text not null default 'pending'
        check (clinical_review_status in (
            'not_started', 'pending', 'reviewed', 'referral_made', 'urgent_referral'
        )),
    next_followup_due_date date,
    data_json jsonb not null default '{}'::jsonb,
    created_by text not null,
    created_at timestamptz not null default now(),
    constraint longitudinal_visit_unique_id_research unique (id, research_id),
    constraint longitudinal_next_visit_after_current check (
        next_followup_due_date is null or next_followup_due_date > visit_date
    )
);

create table if not exists public.neurohealth_longitudinal_events (
    id uuid primary key default gen_random_uuid(),
    research_id text not null
        references public.neurohealth_longitudinal_enrolments(research_id)
        on update cascade on delete restrict,
    visit_id uuid,
    event_type text not null
        check (event_type in (
            'incident_stroke', 'recurrent_stroke', 'transient_ischaemic_attack',
            'hospitalisation', 'mild_cognitive_impairment_diagnosis',
            'dementia_syndrome_diagnosis', 'other_clinical_diagnosis',
            'medication_change', 'functional_decline', 'functional_improvement',
            'death', 'other'
        )),
    event_date date not null,
    event_value text not null,
    verification_status text not null
        check (verification_status in (
            'self_reported', 'caregiver_reported', 'documented',
            'clinician_verified', 'adjudicated'
        )),
    event_source text not null
        check (event_source in (
            'participant_report', 'caregiver_report', 'medical_record',
            'facility_clinician', 'adjudication_panel', 'health_registry', 'other'
        )),
    verified_by_code text,
    data_json jsonb not null default '{}'::jsonb,
    created_by text not null,
    created_at timestamptz not null default now(),
    constraint longitudinal_event_visit_same_participant_fk
        foreign key (visit_id, research_id)
        references public.neurohealth_longitudinal_visits(id, research_id)
        on update cascade on delete restrict,
    constraint longitudinal_verified_event_has_reviewer check (
        verification_status not in ('clinician_verified', 'adjudicated')
        or verified_by_code is not null
    )
);

create index if not exists neurohealth_longitudinal_enrolments_status_idx
    on public.neurohealth_longitudinal_enrolments(follow_up_status, created_at desc);
create index if not exists neurohealth_longitudinal_enrolments_country_idx
    on public.neurohealth_longitudinal_enrolments(country, state_province);
create index if not exists neurohealth_longitudinal_visits_participant_date_idx
    on public.neurohealth_longitudinal_visits(research_id, visit_date, created_at);
create unique index if not exists neurohealth_longitudinal_one_baseline_per_participant_idx
    on public.neurohealth_longitudinal_visits(research_id)
    where visit_type = 'baseline' and visit_status in ('completed', 'partial');
create index if not exists neurohealth_longitudinal_visits_due_idx
    on public.neurohealth_longitudinal_visits(next_followup_due_date)
    where next_followup_due_date is not null;
create index if not exists neurohealth_longitudinal_events_participant_date_idx
    on public.neurohealth_longitudinal_events(research_id, event_date, created_at);
create index if not exists neurohealth_longitudinal_events_type_idx
    on public.neurohealth_longitudinal_events(event_type, verification_status);

-- Keep the participant-level next appointment date aligned with the latest
-- visit that supplied a new follow-up due date.
create or replace function public.anhi_update_longitudinal_next_due_date()
returns trigger
language plpgsql
security invoker
set search_path = public
as $$
begin
    update public.neurohealth_longitudinal_enrolments e
    set next_followup_due_date = (
            select v.next_followup_due_date
            from public.neurohealth_longitudinal_visits v
            where v.research_id = new.research_id
              and v.next_followup_due_date is not null
            order by v.visit_date desc, v.created_at desc
            limit 1
        ),
        updated_at = now()
    where e.research_id = new.research_id;
    return new;
end;
$$;

drop trigger if exists anhi_longitudinal_visit_next_due
    on public.neurohealth_longitudinal_visits;
create trigger anhi_longitudinal_visit_next_due
after insert or update of next_followup_due_date
on public.neurohealth_longitudinal_visits
for each row
execute function public.anhi_update_longitudinal_next_due_date();

alter table public.neurohealth_longitudinal_enrolments enable row level security;
alter table public.neurohealth_longitudinal_visits enable row level security;
alter table public.neurohealth_longitudinal_events enable row level security;

-- Backend-only access. No direct browser access using anon/authenticated keys.
revoke all on public.neurohealth_longitudinal_enrolments from anon, authenticated;
revoke all on public.neurohealth_longitudinal_visits from anon, authenticated;
revoke all on public.neurohealth_longitudinal_events from anon, authenticated;
grant all on public.neurohealth_longitudinal_enrolments to service_role;
grant all on public.neurohealth_longitudinal_visits to service_role;
grant all on public.neurohealth_longitudinal_events to service_role;
