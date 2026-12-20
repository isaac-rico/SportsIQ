begin;

create table public.sportsiq_saved_answers (
    id uuid primary key default gen_random_uuid(),
    user_id uuid not null default auth.uid() references auth.users(id) on delete cascade,
    question text not null check (length(trim(question)) between 1 and 2000),
    answer text not null check (length(trim(answer)) between 1 and 5000),
    citation_ids text[] not null check (cardinality(citation_ids) between 1 and 3),
    created_at timestamptz not null default now()
);

create index sportsiq_saved_by_user on public.sportsiq_saved_answers (user_id, created_at desc);
alter table public.sportsiq_saved_answers enable row level security;
revoke all on public.sportsiq_saved_answers from public, anon, authenticated;
grant select, delete on public.sportsiq_saved_answers to authenticated;
grant insert (question, answer, citation_ids) on public.sportsiq_saved_answers to authenticated;

create policy own_saved_answers on public.sportsiq_saved_answers
    for all to authenticated
    using (user_id = (select auth.uid()))
    with check (user_id = (select auth.uid()));

commit;
