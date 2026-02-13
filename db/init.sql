CREATE TABLE IF NOT EXISTS sources (
  id SERIAL PRIMARY KEY,
  name TEXT UNIQUE NOT NULL,
  lang TEXT NOT NULL CHECK (lang IN ('en', 'he', 'ar')),
  rss_url TEXT NOT NULL,
  enabled BOOLEAN NOT NULL DEFAULT TRUE,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS articles_raw (
  id BIGSERIAL PRIMARY KEY,
  source_id INT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
  url TEXT NOT NULL,
  title TEXT,
  published_at TIMESTAMPTZ,
  fetched_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  summary TEXT,
  raw_entry JSONB NOT NULL,
  UNIQUE (source_id, url)
);

CREATE INDEX IF NOT EXISTS idx_articles_raw_source ON articles_raw(source_id);
CREATE INDEX IF NOT EXISTS idx_articles_raw_published_at ON articles_raw(published_at);
CREATE INDEX IF NOT EXISTS idx_articles_raw_fetched_at ON articles_raw(fetched_at);

CREATE TABLE IF NOT EXISTS israel_article_analysis (
  raw_id BIGINT PRIMARY KEY REFERENCES articles_raw(id) ON DELETE CASCADE,
  source_id INT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
  lang TEXT NOT NULL CHECK (lang IN ('en', 'he', 'ar')),
  is_relevant BOOLEAN NOT NULL,
  relevance_score DOUBLE PRECISION NOT NULL DEFAULT 0,
  matched_terms TEXT[] NOT NULL DEFAULT '{}',
  frame TEXT NOT NULL CHECK (frame IN ('security', 'diplomacy', 'domestic', 'humanitarian', 'legal', 'economy', 'mixed')),
  frame_scores JSONB NOT NULL DEFAULT '{}'::jsonb,
  tone_rule TEXT NOT NULL CHECK (tone_rule IN ('supportive', 'neutral', 'critical')),
  tone_rule_score DOUBLE PRECISION NOT NULL DEFAULT 0,
  tone_model TEXT,
  tone_model_score DOUBLE PRECISION,
  tone_model_margin DOUBLE PRECISION,
  tone_final_source TEXT NOT NULL DEFAULT 'rule' CHECK (tone_final_source IN ('rule', 'model')),
  tone TEXT NOT NULL CHECK (tone IN ('supportive', 'neutral', 'critical')),
  tone_score DOUBLE PRECISION NOT NULL DEFAULT 0,
  top_terms TEXT[] NOT NULL DEFAULT '{}',
  snippet TEXT,
  analyzed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_israel_analysis_relevance ON israel_article_analysis(is_relevant, relevance_score DESC);
CREATE INDEX IF NOT EXISTS idx_israel_analysis_source_lang ON israel_article_analysis(source_id, lang);
CREATE INDEX IF NOT EXISTS idx_israel_analysis_frame ON israel_article_analysis(frame);
CREATE INDEX IF NOT EXISTS idx_israel_analysis_tone ON israel_article_analysis(tone);
CREATE INDEX IF NOT EXISTS idx_israel_analysis_tone_final_source ON israel_article_analysis(tone_final_source);
CREATE INDEX IF NOT EXISTS idx_israel_analysis_analyzed_at ON israel_article_analysis(analyzed_at DESC);

CREATE TABLE IF NOT EXISTS pipeline_runs (
  id BIGSERIAL PRIMARY KEY,
  started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  ended_at TIMESTAMPTZ,
  status TEXT NOT NULL CHECK (status IN ('running', 'success', 'failed')),
  max_entries_per_source INT NOT NULL,
  sources_configured INT NOT NULL,
  entries_seen INT NOT NULL DEFAULT 0,
  inserted_new INT NOT NULL DEFAULT 0,
  relevant_flagged INT NOT NULL DEFAULT 0,
  anomalies_count INT NOT NULL DEFAULT 0,
  error_summary TEXT
);

CREATE INDEX IF NOT EXISTS idx_pipeline_runs_started_at ON pipeline_runs(started_at DESC);
CREATE INDEX IF NOT EXISTS idx_pipeline_runs_status ON pipeline_runs(status);

CREATE TABLE IF NOT EXISTS source_ingest_metrics (
  id BIGSERIAL PRIMARY KEY,
  run_id BIGINT NOT NULL REFERENCES pipeline_runs(id) ON DELETE CASCADE,
  source_id INT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
  source_name TEXT NOT NULL,
  lang TEXT NOT NULL CHECK (lang IN ('en', 'he', 'ar')),
  feed_ok BOOLEAN NOT NULL DEFAULT TRUE,
  feed_status INT,
  feed_bozo BOOLEAN NOT NULL DEFAULT FALSE,
  feed_error TEXT,
  fetch_duration_ms INT NOT NULL DEFAULT 0,
  fetched_entries INT NOT NULL DEFAULT 0,
  entries_seen INT NOT NULL DEFAULT 0,
  inserted_count INT NOT NULL DEFAULT 0,
  relevant_count INT NOT NULL DEFAULT 0,
  relevant_ratio DOUBLE PRECISION NOT NULL DEFAULT 0,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_source_ingest_metrics_run_id ON source_ingest_metrics(run_id);
CREATE INDEX IF NOT EXISTS idx_source_ingest_metrics_source_id ON source_ingest_metrics(source_id);
CREATE INDEX IF NOT EXISTS idx_source_ingest_metrics_created_at ON source_ingest_metrics(created_at DESC);

CREATE TABLE IF NOT EXISTS pipeline_anomalies (
  id BIGSERIAL PRIMARY KEY,
  run_id BIGINT NOT NULL REFERENCES pipeline_runs(id) ON DELETE CASCADE,
  source_id INT REFERENCES sources(id) ON DELETE SET NULL,
  source_name TEXT,
  anomaly_type TEXT NOT NULL,
  severity TEXT NOT NULL CHECK (severity IN ('info', 'warn', 'high')),
  message TEXT NOT NULL,
  details JSONB NOT NULL DEFAULT '{}'::jsonb,
  detected_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_pipeline_anomalies_run_id ON pipeline_anomalies(run_id);
CREATE INDEX IF NOT EXISTS idx_pipeline_anomalies_detected_at ON pipeline_anomalies(detected_at DESC);
CREATE INDEX IF NOT EXISTS idx_pipeline_anomalies_severity ON pipeline_anomalies(severity);
