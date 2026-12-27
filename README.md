# FitSync

FitSync is a personal-use wardrobe app built by Group 8 for Workshop 2 (BAXU 3923), Faculty of AI and Cyber Security, UTeM. It is a non-commercial academic prototype.

This repository also holds the group's Computational Intelligence (BAXI2123) project for Module 6. See [`ci/README.md`](ci/README.md).

The app focuses on two modules:

| Module | What it does |
|---|---|
| **Wardrobe** (`/`) | Add, tag, edit, filter, and delete clothing items; remove photo backgrounds; record and edit wear history. |
| **Insights** (`/insights`) | Review wear patterns and wardrobe gaps, and check or save a potential purchase. |

Authentication and password recovery are available at `/login` and `/reset-password`.

## Architecture

```
Browser (React + Vite, Netlify)
 ├─ Supabase: Auth, Postgres (RLS), Storage (wardrobe-images)
 └─ FitSync AI service (FastAPI, Google Cloud Run)  ← VITE_AI_URL
      /tag /embed /insights /shopping-check
```

## Tech stack

- **Frontend**: React, TypeScript, Vite, Tailwind CSS, React Router
- **Backend**: Supabase Auth, Postgres with RLS, and Storage
- **AI service**: Python, FastAPI, Fashion-CLIP, SegFormer clothes segmentation, and scikit-learn models
- **Hosting**: Netlify (frontend), Google Cloud Run (AI service)

## Getting started

### Prerequisites

- Node.js 22+ and npm
- A Supabase project (URL and anon key)
- Python 3.11 for the optional AI service

### Install and run

```bash
git clone https://github.com/Darknight67456/fitsynnpc.git
cd fitsynnpc
npm install
cp .env.example .env   # then fill in the values
npm run dev
```

### Environment variables

| Variable | Required | Description |
|---|---|---|
| `VITE_SUPABASE_URL` | Yes | Supabase project URL |
| `VITE_SUPABASE_ANON_KEY` | Yes | Supabase anon (public) key |
| `VITE_AI_URL` | For AI tagging and Insights | FitSync AI service URL (defaults to `http://localhost:8000`) |

Every `VITE_*` value is visible in the browser. Never put a Supabase service-role key or AI provider secret in a `VITE_*` variable.

## Supabase setup

The app uses `clothing_items`, `wear_log`, and the `wardrobe-images` storage bucket. Row-level security should restrict records and files to their owner.

For a new Supabase project, run `supabase/schema.sql` once in Supabase SQL Editor. It creates both tables, row-level security, the `wardrobe-images` bucket and the login helper in one go.

For an existing project, run the relevant SQL helpers once in Supabase SQL Editor:

- `supabase/account_exists.sql` — optional account-existence helper used by authentication
- `supabase/add_accessory_types.sql`, `supabase/add_dress_category.sql`, and `supabase/add_occasions.sql` — Wardrobe fields and category options
- `supabase/add_shopping.sql` — potential purchases stored as `considering` items
- `supabase/wear_log.sql` — dated wear history

Configure local and deployed URLs in Supabase Authentication → URL Configuration so email and Google sign-in redirects return to the app.

## AI service

Wardrobe uses `/tag` for suggested item tags and `/embed` for photo fingerprints. Insights uses `/insights` and `/shopping-check`.

```bash
cd ai
pip install -r requirements.txt
cd service
uvicorn main:app --reload --port 8000
```

Optional server-side `GEMINI_API_KEY` or `ANTHROPIC_API_KEY` values enable the natural-language summary on the Insights report. Keep provider keys in the AI service environment, never in the frontend.

Optional trained tag and item-type classifiers can be produced using the retained training code in `ai/deepfashion/` and `ai/polyvore/`. The service falls back to Fashion-CLIP-based tagging if trained classifiers are absent. Dataset terms and citations are in [`ai/DATASETS.md`](ai/DATASETS.md).

Polyvore item-type training also needs the dataset image loader; install the training dependencies with `pip install -r ai/requirements-training.txt`. The AI service container uses only `ai/requirements.txt`.

## Scripts

| Command | What it does |
|---|---|
| `npm run dev` | Start the frontend development server |
| `npm run build` | Type-check and build to `dist/` |
| `npm run lint` | Run ESLint |
| `npm test` | Run the frontend test suite |
| `npm run preview` | Serve the production build locally |

`npm run build` publishes to `dist/`; the Netlify configuration includes the SPA redirect for React Router routes.
