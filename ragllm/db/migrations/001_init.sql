CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

DO $$ BEGIN
  CREATE TYPE doc_status AS ENUM ('pending','parsing','indexed','failed');
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

CREATE TABLE IF NOT EXISTS collections (
  id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  name        text NOT NULL UNIQUE,
  description text,
  created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS documents (
  id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  collection_id uuid NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
  source        text NOT NULL DEFAULT 'file',     -- file / gmail / feedback
  filename      text NOT NULL,                    -- 檔案相對路徑；信件為主旨
  external_id   text,                             -- 信件 RFC Message-ID
  thread_key    text,
  sent_at       timestamptz,
  storage_path  text NOT NULL DEFAULT '',
  mime          text NOT NULL,
  sha256        char(64) NOT NULL,
  status        doc_status NOT NULL DEFAULT 'pending',
  error         text,
  page_count    int,
  meta          jsonb NOT NULL DEFAULT '{}',
  created_at    timestamptz NOT NULL DEFAULT now(),
  updated_at    timestamptz NOT NULL DEFAULT now(),
  UNIQUE (collection_id, sha256)
);
CREATE UNIQUE INDEX IF NOT EXISTS documents_external ON documents (collection_id, external_id) WHERE external_id IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS documents_path ON documents (collection_id, filename) WHERE source = 'file';

CREATE TABLE IF NOT EXISTS parents (
  id           bigserial PRIMARY KEY,
  document_id  uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  ord          int NOT NULL,
  kind         text NOT NULL,
  heading_path text[] NOT NULL DEFAULT '{}',
  page_start   int,
  page_end     int,
  text         text NOT NULL,
  tokens       int NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
  id            bigserial PRIMARY KEY,
  parent_id     bigint REFERENCES parents(id) ON DELETE CASCADE,
  document_id   uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  collection_id uuid NOT NULL,
  kind          text NOT NULL,                    -- text / table / table_summary / image / slide / doc_card / mail / feedback
  page          int,
  lang          text NOT NULL,
  sent_at       timestamptz,
  text          text NOT NULL,
  text_norm     text NOT NULL,
  header        text NOT NULL,
  tokens        int NOT NULL,
  dense         halfvec(1024) NOT NULL,
  sparse        sparsevec(250002) NOT NULL,
  meta          jsonb NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS chunks_dense_hnsw  ON chunks USING hnsw (dense halfvec_cosine_ops) WITH (m = 16, ef_construction = 128);
CREATE INDEX IF NOT EXISTS chunks_sparse_hnsw ON chunks USING hnsw (sparse sparsevec_ip_ops);
CREATE INDEX IF NOT EXISTS chunks_trgm        ON chunks USING gin (text_norm gin_trgm_ops);
CREATE INDEX IF NOT EXISTS chunks_coll_time   ON chunks (collection_id, sent_at);
CREATE INDEX IF NOT EXISTS chunks_doc         ON chunks (document_id);

CREATE TABLE IF NOT EXISTS ingest_jobs (
  id          bigserial PRIMARY KEY,
  document_id uuid REFERENCES documents(id) ON DELETE CASCADE,
  path        text NOT NULL,
  collection  text NOT NULL,
  status      text NOT NULL DEFAULT 'queued',
  attempts    int NOT NULL DEFAULT 0,
  error       text,
  created_at  timestamptz NOT NULL DEFAULT now(),
  started_at  timestamptz,
  finished_at timestamptz
);
CREATE INDEX IF NOT EXISTS ingest_jobs_queued ON ingest_jobs (created_at) WHERE status = 'queued';

CREATE TABLE IF NOT EXISTS sync_state (
  name  text PRIMARY KEY,           -- 例：gmail
  value text NOT NULL,              -- Gmail historyId
  updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS query_logs (
  id             bigserial PRIMARY KEY,
  question       text NOT NULL,
  question_norm  text NOT NULL,
  intent         text NOT NULL,
  date_from      timestamptz,
  date_to        timestamptz,
  candidates     jsonb NOT NULL,
  answer         text,
  citations      jsonb,
  model          text,
  timings_ms     jsonb NOT NULL,
  created_at     timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS feedback (
  id               bigserial PRIMARY KEY,
  query_log_id     bigint NOT NULL REFERENCES query_logs(id) ON DELETE CASCADE,
  rating           smallint NOT NULL CHECK (rating IN (-1, 1)),
  comment          text,
  corrected_answer text,
  document_id      uuid REFERENCES documents(id) ON DELETE SET NULL,
  created_at       timestamptz NOT NULL DEFAULT now()
);
