# EduMind AI

AI-powered PDF study assistant with cited RAG answers, cached important topics, MCQ quizzes, and progress tracking.

- **Live Frontend (Vercel):** https://edumind-ai-ten-blond.vercel.app
- **GitHub Repository:** https://github.com/Roshni61/edumind-ai

## Architecture

```text
.
├── config.py                  # Provider, model, chunking, and retrieval settings
├── .env.example               # Backend environment variable template
├── requirements.txt           # Backend + test dependencies
├── backend/
│   ├── main.py                # FastAPI API with Supabase Auth verification
│   └── requirements.txt       # Backend runtime dependencies
├── core/
│   ├── pdf_reader.py          # Page-wise PDF extraction
│   ├── chunker.py             # Page-aware RecursiveCharacterTextSplitter
│   ├── vector_store.py        # Supabase pgvector storage & Gemini/Ollama embeddings
│   ├── rag.py                 # Grounded RAG answers, metadata citations, NOT_FOUND handling
│   └── study.py               # Batched topics, MCQ generation/grading, progress summary
├── frontend/                  # React + TypeScript + Vite + Tailwind web app
├── supabase/
│   └── schema.sql             # pgvector tables, RLS policies, and match_chunks RPC
├── eval/
│   ├── questions.json         # 10-question evaluation set (7 answerable, 3 unanswerable)
│   └── evaluate.py            # Offline fixture & live evaluation harness
└── tests/                     # pytest suite
```

## Setup

### 1. Database (Supabase)

Run [supabase/schema.sql](supabase/schema.sql) in your Supabase project's SQL Editor to enable `pgvector`, create `documents`, `chunks`, `document_topics`, `quizzes`, and `attempts` with Row Level Security, and register `match_chunks`.

### 2. Backend

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `LLM_PROVIDER` (`gemini` or `ollama`), `GEMINI_API_KEY`, `SUPABASE_URL`, and `SUPABASE_SERVICE_KEY` in `.env` (never commit real keys).

> Note: Supabase `chunks.embedding` uses `vector(768)`, matching `gemini-embedding-2` at 768 dimensions.

Run the API:

```powershell
uvicorn backend.main:app --reload
```

Endpoints:
- `GET /health` — public health check
- `POST /documents` — authenticated PDF upload (max 10 MB)
- `GET /documents` — authenticated document list
- `POST /ask` — grounded RAG answer with page citations
- `POST /topics` — batched important topics (max 10, cached in Supabase)
- `POST /quiz` — generate 5 or 10 MCQs (correct answers stay server-side)
- `POST /quiz/{id}/submit` — grade once per quiz and store attempt
- `GET /progress` — quiz history, topic averages, and weak topics (`< 60%`)

### 3. Frontend

```powershell
cd frontend
npm install
Copy-Item .env.example .env
npm run dev
```

Set `VITE_API_URL`, `VITE_SUPABASE_URL`, and `VITE_SUPABASE_ANON_KEY` in `frontend/.env`.

## Testing & Evaluation

Run unit tests:

```powershell
pytest -v
```

Run the 10-question evaluation and `MAX_DISTANCE` sweep:

```powershell
python -m eval.evaluate --sweep
```

Run live against an indexed PDF in Supabase:

```powershell
python -m eval.evaluate --live dbms.pdf
```

Build the frontend:

```powershell
cd frontend
npm run build
```

## Deploy Backend on Render

No files are saved to local disk: uploaded PDFs are parsed in memory and stored in Supabase.

1. Push the repository to GitHub/GitLab.
2. In Render, choose **New → Blueprint** and select this repository (reads [render.yaml](render.yaml)).
3. Fill in the secret/environment values prompted by Render:
   - `LLM_PROVIDER=gemini` (pre-filled)
   - `GEMINI_API_KEY`
   - `SUPABASE_URL`
   - `SUPABASE_SERVICE_KEY`
   - `FRONTEND_ORIGIN` (your deployed frontend URL, without a trailing slash)
4. Deploy. Render builds with `pip install -r backend/requirements.txt`, starts `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`, and checks `/health`.
5. Verify the deployment:
   ```text
   https://<app>.onrender.com/health  ->  {"status":"ok"}
   ```

## Deploy Frontend on Vercel

1. In Vercel, import this repository and set **Root Directory** to `frontend`.
2. Vercel detects Vite automatically and uses [frontend/vercel.json](frontend/vercel.json) for SPA rewrites (`/(.*)` → `/index.html`).
3. Set the three environment variables in Vercel (**Settings → Environment Variables**):
   - `VITE_API_URL` — your Render backend URL (e.g. `https://<app>.onrender.com`)
   - `VITE_SUPABASE_URL` — your Supabase project URL
   - `VITE_SUPABASE_ANON_KEY` — your Supabase anon/public key
4. Deploy the site and copy its production URL (e.g. `https://<site>.vercel.app`).
5. On Render, set `FRONTEND_ORIGIN` to **only** that exact Vercel URL (without a trailing slash). Wildcards and extra origins are not enabled by default.
6. In Supabase (**Authentication → URL Configuration**):
   - Set **Site URL** to `https://<site>.vercel.app`
   - Add `https://<site>.vercel.app` and `https://<site>.vercel.app/**` to **Redirect URLs**
7. Verify the live site: sign in with email, upload a PDF, ask a question, and confirm the answer includes page citations.

