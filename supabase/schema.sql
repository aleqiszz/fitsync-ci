-- FitSync: full database setup for a NEW Supabase project (Wardrobe + Insights).
-- Run once in Supabase > SQL Editor > New query > paste all > Run. Safe to run twice.
-- It does the same as the separate helper files in this folder, plus the clothing_items table
-- and the wardrobe-images storage bucket, which those helpers assume already exist.

-- 1. Clothing items: owned clothes and "thinking of buying" pieces (status = 'considering')
create table if not exists public.clothing_items (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null default auth.uid() references auth.users(id) on delete cascade,
  name text not null,
  image_url text,
  category text not null,
  subtype text,
  color text not null default '#808080',
  pattern text not null default 'plain',
  fabric text,
  season text not null default 'all-season',
  formality smallint not null default 3,
  formality_levels smallint[],
  tags text[] not null default '{}',
  wear_count integer not null default 0,
  last_worn_at date,
  embedding double precision[],
  color_feat double precision[],
  status text not null default 'owned',
  price numeric,
  brand text,
  store_url text,
  created_at timestamptz not null default now()
);

alter table public.clothing_items drop constraint if exists clothing_items_category_check;
alter table public.clothing_items add constraint clothing_items_category_check
  check (category in ('top', 'bottom', 'dress', 'outerwear', 'shoes', 'accessory'));
alter table public.clothing_items drop constraint if exists clothing_items_status_check;
alter table public.clothing_items add constraint clothing_items_status_check
  check (status in ('owned', 'considering'));

create index if not exists clothing_items_status_idx on public.clothing_items (user_id, status);

alter table public.clothing_items enable row level security;
drop policy if exists "own clothing items" on public.clothing_items;
create policy "own clothing items" on public.clothing_items
  for all
  using (auth.uid() = user_id)
  with check (auth.uid() = user_id);

-- 2. Wear log: one row per day an item was worn
create table if not exists public.wear_log (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null default auth.uid() references auth.users(id) on delete cascade,
  item_id uuid not null references public.clothing_items(id) on delete cascade,
  worn_on date not null,
  created_at timestamptz not null default now()
);

create index if not exists wear_log_item_idx on public.wear_log (item_id, worn_on desc);

alter table public.wear_log enable row level security;
drop policy if exists "own wear log" on public.wear_log;
create policy "own wear log" on public.wear_log
  for all
  using (auth.uid() = user_id)
  with check (auth.uid() = user_id);

-- New Supabase projects do not grant table access to signed-in users by default.
-- RLS above still limits every user to their own rows.
grant select, insert, update, delete on public.clothing_items to authenticated, service_role;
grant select, insert, update, delete on public.wear_log to authenticated, service_role;

-- 3. Photo storage: public read (the app uses public URLs), each user writes only in their own folder (<user id>/...)
insert into storage.buckets (id, name, public)
values ('wardrobe-images', 'wardrobe-images', true)
on conflict (id) do nothing;

drop policy if exists "wardrobe images upload own" on storage.objects;
create policy "wardrobe images upload own" on storage.objects
  for insert to authenticated
  with check (bucket_id = 'wardrobe-images' and (storage.foldername(name))[1] = auth.uid()::text);

drop policy if exists "wardrobe images update own" on storage.objects;
create policy "wardrobe images update own" on storage.objects
  for update to authenticated
  using (bucket_id = 'wardrobe-images' and (storage.foldername(name))[1] = auth.uid()::text);

drop policy if exists "wardrobe images delete own" on storage.objects;
create policy "wardrobe images delete own" on storage.objects
  for delete to authenticated
  using (bucket_id = 'wardrobe-images' and (storage.foldername(name))[1] = auth.uid()::text);

-- 4. Login helper: tells "no account yet" apart from "wrong password" (answers yes/no only)
create or replace function public.account_exists(lookup_email text)
returns boolean
language plpgsql
security definer
set search_path = public, auth
as $$
begin
  if lookup_email is null or length(btrim(lookup_email)) = 0 then
    return false;
  end if;
  return exists (
    select 1
    from auth.users
    where lower(email) = lower(btrim(lookup_email))
  );
end;
$$;

revoke all on function public.account_exists(text) from public;
grant execute on function public.account_exists(text) to anon, authenticated;
