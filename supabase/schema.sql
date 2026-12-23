-- EduMind AI Supabase schema (pgvector, cosine distance, RLS)

create extension if not exists vector;

create table if not exists documents (
    id uuid primary key default gen_random_uuid(),
    user_id uuid not null,
    filename text not null,
    content_hash text not null,
    created_at timestamptz not null default now(),
    unique (user_id, content_hash)
);

create index if not exists idx_documents_user_filename
    on documents (user_id, filename);

create table if not exists chunks (
    id uuid primary key default gen_random_uuid(),
    document_id uuid not null references documents(id) on delete cascade,
    chunk_id text not null,
    page integer not null,
    text text not null,
    embedding vector(768) not null,
    created_at timestamptz not null default now(),
    unique (document_id, chunk_id)
);

create index if not exists idx_chunks_document_id
    on chunks (document_id);

create index if not exists idx_chunks_embedding_hnsw
    on chunks using hnsw (embedding vector_cosine_ops);

-- Row Level Security: backend uses the service_role key (never exposed to clients).
alter table documents enable row level security;
alter table chunks enable row level security;

drop policy if exists "Users manage own documents" on documents;
create policy "Users manage own documents"
    on documents
    for all
    using (auth.uid() = user_id)
    with check (auth.uid() = user_id);

drop policy if exists "Users manage own chunks" on chunks;
create policy "Users manage own chunks"
    on chunks
    for all
    using (
        exists (
            select 1
            from documents d
            where d.id = chunks.document_id
              and d.user_id = auth.uid()
        )
    )
    with check (
        exists (
            select 1
            from documents d
            where d.id = chunks.document_id
              and d.user_id = auth.uid()
        )
    );

create table if not exists document_topics (
    id uuid primary key default gen_random_uuid(),
    document_id uuid not null unique references documents(id) on delete cascade,
    topics jsonb not null,
    created_at timestamptz not null default now()
);

alter table document_topics enable row level security;

drop policy if exists "Users manage own document topics" on document_topics;
create policy "Users manage own document topics"
    on document_topics
    for all
    using (
        exists (
            select 1
            from documents d
            where d.id = document_topics.document_id
              and d.user_id = auth.uid()
        )
    )
    with check (
        exists (
            select 1
            from documents d
            where d.id = document_topics.document_id
              and d.user_id = auth.uid()
        )
    );

-- Quiz storage: correct answers live server-side only (no client SELECT policy).
create table if not exists quizzes (
    id uuid primary key default gen_random_uuid(),
    user_id uuid not null,
    document_id uuid references documents(id) on delete cascade,
    topic text not null,
    question_count integer not null check (question_count in (5, 10)),
    questions jsonb not null,
    created_at timestamptz not null default now()
);

create index if not exists idx_quizzes_user_id
    on quizzes (user_id, created_at desc);

alter table quizzes enable row level security;

-- Quiz attempts: one attempt per quiz, scoped by user_id with RLS.
create table if not exists attempts (
    id uuid primary key default gen_random_uuid(),
    quiz_id uuid not null unique references quizzes(id) on delete cascade,
    user_id uuid not null,
    topic text not null,
    score integer not null check (score >= 0),
    total integer not null check (total > 0),
    percentage double precision not null check (percentage >= 0 and percentage <= 100),
    answers jsonb not null,
    created_at timestamptz not null default now()
);

create index if not exists idx_attempts_user_created
    on attempts (user_id, created_at desc);

alter table attempts enable row level security;

drop policy if exists "Users read own attempts" on attempts;
create policy "Users read own attempts"
    on attempts
    for select
    using (auth.uid() = user_id);

-- Similarity search using cosine distance (<=>), scoped by user and optional document.
create or replace function match_chunks(
    query_embedding vector(768),
    match_count integer default 4,
    p_user_id uuid default null,
    p_document_id uuid default null
)
returns table (
    id uuid,
    document_id uuid,
    file text,
    page integer,
    text text,
    distance double precision
)
language sql
stable
security invoker
as $$
    select
        c.id,
        c.document_id,
        d.filename as file,
        c.page,
        c.text,
        (c.embedding <=> query_embedding)::double precision as distance
    from chunks c
    join documents d on d.id = c.document_id
    where d.user_id = p_user_id
      and (p_document_id is null or c.document_id = p_document_id)
    order by c.embedding <=> query_embedding asc
    limit match_count;
$$;
