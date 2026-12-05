-- Predictions made after the matches were played. Kept apart from the live history.
-- Run once in the Supabase SQL editor.

create table if not exists public.backfill_predictions (
  model_key        text        not null check (model_key in ('lean', 'nn', 'goals')),
  home             text        not null,
  away             text        not null,
  fixture_date     date        not null,
  model_version    text        not null,
  p_home           double precision not null,
  p_draw           double precision not null,
  p_away           double precision not null,
  home_goals       int         not null,
  away_goals       int         not null,
  result           text        not null check (result in ('H', 'D', 'A')),
  predicted_result text        not null check (predicted_result in ('H', 'D', 'A')),
  correct          boolean     not null,
  log_loss         double precision not null,
  predicted_at     timestamptz not null,
  primary key (model_key, home, away, fixture_date)
);

-- For a table created before Lean was added: widen the allowed model keys.
alter table public.backfill_predictions drop constraint if exists backfill_predictions_model_key_check;
alter table public.backfill_predictions add constraint backfill_predictions_model_key_check
  check (model_key in ('lean', 'nn', 'goals'));

alter table public.backfill_predictions enable row level security;

-- The website's public key may read, never write.
grant select on public.backfill_predictions to anon, authenticated;
grant select, insert, update, delete on public.backfill_predictions to service_role;

drop policy if exists "public read" on public.backfill_predictions;
create policy "public read" on public.backfill_predictions
  for select to anon, authenticated using (true);
