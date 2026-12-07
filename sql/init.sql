-- =========================================================================
-- INISIALISASI DATA WAREHOUSE TERPISAH DARI METADATA AIRFLOW
-- =========================================================================
CREATE DATABASE dw_macroekonomi;
\c dw_macroekonomi;

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- =========================================================================
-- 1. TABEL DIMENSI (STAR SCHEMA GOLD LAYER)
-- =========================================================================

-- Dimensi 1: Kalender Bursa & Tanggal
CREATE TABLE dim_date (
    date_key INT PRIMARY KEY, -- Format YYYYMMDD
    full_date DATE NOT NULL UNIQUE,
    day_name VARCHAR(15) NOT NULL,
    month_name VARCHAR(15) NOT NULL,
    quarter INT NOT NULL,
    year INT NOT NULL,
    is_trading_day BOOLEAN NOT NULL DEFAULT TRUE
);

INSERT INTO dim_date (date_key, full_date, day_name, month_name, quarter, year, is_trading_day)
SELECT
    TO_CHAR(d, 'YYYYMMDD')::INT,
    d::DATE,
    TRIM(TO_CHAR(d, 'Day')),
    TRIM(TO_CHAR(d, 'Month')),
    EXTRACT(QUARTER FROM d)::INT,
    EXTRACT(YEAR FROM d)::INT,
    CASE WHEN EXTRACT(ISODOW FROM d) IN (6, 7) THEN FALSE ELSE TRUE END
FROM GENERATE_SERIES('2025-01-01'::DATE, '2027-12-31'::DATE, '1 day'::INTERVAL) AS d
ON CONFLICT (date_key) DO NOTHING;

-- Dimensi 2: Sumber Media & Bobot Kredibilitas (Tier 1 - Tier 4)
CREATE TABLE dim_media_source (
    source_id SERIAL PRIMARY KEY,
    domain_name VARCHAR(120) NOT NULL UNIQUE,
    media_name VARCHAR(120) NOT NULL,
    media_tier VARCHAR(30) NOT NULL CHECK (
        media_tier IN ('TIER_1_REGULATOR', 'TIER_2_FINANCIAL', 'TIER_3_GENERAL_NEWS', 'TIER_4_RETAIL_COMMUNITY')
    ),
    credibility_weight NUMERIC(3, 2) NOT NULL DEFAULT 1.00
);

INSERT INTO dim_media_source (domain_name, media_name, media_tier, credibility_weight) VALUES
('bi.go.id', 'Bank Indonesia Official', 'TIER_1_REGULATOR', 1.50),
('bps.go.id', 'Badan Pusat Statistik Official', 'TIER_1_REGULATOR', 1.50),
('kemenkeu.go.id', 'Kementerian Keuangan Official', 'TIER_1_REGULATOR', 1.50),
('bisnis.com', 'Bisnis Indonesia', 'TIER_2_FINANCIAL', 1.00),
('kontan.co.id', 'Kontan Finansial', 'TIER_2_FINANCIAL', 1.00),
('investor.id', 'Investor Daily', 'TIER_2_FINANCIAL', 1.00),
('bloombergtechnoz.com', 'Bloomberg Technoz', 'TIER_2_FINANCIAL', 1.00),
('katadata.co.id', 'Katadata Indonesia', 'TIER_2_FINANCIAL', 1.00),
('antaranews.com', 'LKBN Antara', 'TIER_3_GENERAL_NEWS', 0.80),
('detik.com', 'Detik Finance & News', 'TIER_3_GENERAL_NEWS', 0.60),
('kompas.com', 'Kompas Nasional', 'TIER_3_GENERAL_NEWS', 0.60),
('liputan6.com', 'Liputan6 Bisnis', 'TIER_3_GENERAL_NEWS', 0.60),
('tempo.co', 'Tempo Ekonomi', 'TIER_3_GENERAL_NEWS', 0.60),
('merdeka.com', 'Merdeka Ekonomi', 'TIER_3_GENERAL_NEWS', 0.60),
('cnnindonesia.com', 'CNN Indonesia Ekonomi', 'TIER_3_GENERAL_NEWS', 0.60),
('default_unknown', 'Agregator Berita Umum', 'TIER_3_GENERAL_NEWS', 0.50)
ON CONFLICT (domain_name) DO NOTHING;

-- Dimensi 3: Sub-Isu Makroekonomi
CREATE TABLE dim_macro_topic (
    topic_id SERIAL PRIMARY KEY,
    topic_name VARCHAR(50) NOT NULL UNIQUE,
    display_label VARCHAR(100) NOT NULL,
    description TEXT
);

INSERT INTO dim_macro_topic (topic_name, display_label, description) VALUES
('MONETER', 'Kebijakan Moneter & Perbankan', 'Suku bunga acuan BI-Rate, operasi moneter SRBI, dan stabilitas nilai tukar'),
('FISKAL', 'Kebijakan Fiskal & Perpajakan', 'APBN, tarif PPN, cukai, stimulus fiskal, dan subsidi energi'),
('PASAR_MODAL', 'Pasar Modal & Investasi', 'Pergerakan IHSG, indeks LQ45, aliran modal asing (FDI/Portofolio)'),
('SEKTOR_RIIL', 'Inflasi & Daya Beli', 'Indeks Harga Konsumen (IHK), harga pangan/BBM, ketenagakerjaan, dan daya beli')
ON CONFLICT (topic_name) DO NOTHING;

-- Dimensi 4: Versi Pedoman Anotasi NLP (Use Case B)
CREATE TABLE dim_guideline_version (
    guideline_version VARCHAR(20) PRIMARY KEY,
    description TEXT NOT NULL,
    label_taxonomy JSONB NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

INSERT INTO dim_guideline_version (guideline_version, description, label_taxonomy) VALUES
('v1.0', 'Pedoman Pelabelan Sentimen & Emosi Makroekonomi Indonesia (Use Case B)',
 '{"sentiment": ["POSITIF", "NEGATIF", "NETRAL", "AMBIGU"], "emotion": ["OPTIMISME", "KEKHAWATIRAN", "KEPUASAN", "KECEWA", "NETRAL"]}'::JSONB)
ON CONFLICT (guideline_version) DO NOTHING;

-- =========================================================================
-- 2. TABEL FAKTA & HYBRID RAG VECTOR STORE
-- =========================================================================

-- Fakta 1: Sentimen & Emosi Berita Makroekonomi (Stream + Batch Unified)
CREATE TABLE fact_news_sentiment (
    news_id BIGSERIAL PRIMARY KEY,
    event_id VARCHAR(64) NOT NULL,
    date_key INT NOT NULL REFERENCES dim_date(date_key),
    source_id INT NOT NULL REFERENCES dim_media_source(source_id),
    topic_id INT NOT NULL REFERENCES dim_macro_topic(topic_id),
    title_hash VARCHAR(64) NOT NULL, -- SHA-256 Business Key untuk Idempotent Upsert
    url_canonical TEXT NOT NULL,
    title_text TEXT NOT NULL,
    lead_paragraph TEXT,
    predicted_sentiment VARCHAR(15) NOT NULL CHECK (predicted_sentiment IN ('POSITIF', 'NEGATIF', 'NETRAL', 'AMBIGU')),
    sentiment_score NUMERIC(4, 3) NOT NULL, -- Rentang -1.000 s/d +1.000
    confidence_score NUMERIC(4, 3) NOT NULL CHECK (confidence_score BETWEEN 0.000 AND 1.000),
    primary_emotion VARCHAR(25) NOT NULL DEFAULT 'NETRAL',
    sensationalism_score NUMERIC(4, 3) NOT NULL DEFAULT 0.000,
    is_sensational BOOLEAN NOT NULL DEFAULT FALSE,
    pipeline_channel VARCHAR(10) NOT NULL CHECK (pipeline_channel IN ('STREAM', 'BATCH')),
    model_version VARCHAR(50) NOT NULL DEFAULT 'indobert-onnx-int8-v1',
    quality_flag VARCHAR(15) NOT NULL DEFAULT 'PASSED',
    raw_batch_id VARCHAR(100),
    publish_timestamp TIMESTAMP NOT NULL,
    ingest_timestamp TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    processed_timestamp TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT uq_fact_news_dedup UNIQUE (date_key, title_hash)
);

CREATE INDEX idx_fact_news_date ON fact_news_sentiment(date_key);
CREATE INDEX idx_fact_news_topic ON fact_news_sentiment(topic_id);
CREATE INDEX idx_fact_news_pub_ts ON fact_news_sentiment(publish_timestamp DESC);

-- Fakta 2: Indikator Pasar Riil (Ground Truth IHSG & USD/IDR)
CREATE TABLE fact_macro_market (
    market_fact_id SERIAL PRIMARY KEY,
    date_key INT NOT NULL UNIQUE REFERENCES dim_date(date_key),
    ihsg_close_price NUMERIC(10, 2) NOT NULL,
    ihsg_daily_return_pct NUMERIC(6, 3) NOT NULL,
    usd_idr_rate NUMERIC(10, 2) NOT NULL,
    source_origin VARCHAR(50) NOT NULL DEFAULT 'yfinance',
    batch_id VARCHAR(100),
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Fakta 3: Prediksi & Audit Evidence-Aware LLM (F-12 & NLP Use Case B)
CREATE TABLE fact_llm_predictions (
    prediction_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    input_record_id VARCHAR(100) NOT NULL,
    model_version VARCHAR(80) NOT NULL,
    config_id VARCHAR(10) NOT NULL CHECK (config_id IN ('B0', 'B1', 'B2', 'B3', 'B4', 'B5', 'B6')),
    query_text TEXT NOT NULL,
    predicted_sentiment VARCHAR(15),
    primary_emotion VARCHAR(25),
    calibrated_uncertainty NUMERIC(4, 3) CHECK (calibrated_uncertainty BETWEEN 0.000 AND 1.000),
    rationale_spans JSONB NOT NULL DEFAULT '[]'::JSONB,
    guideline_version VARCHAR(20) REFERENCES dim_guideline_version(guideline_version),
    verdict VARCHAR(20) NOT NULL CHECK (verdict IN ('ANSWERED', 'ABSTAIN', 'ERROR')),
    is_abstain BOOLEAN NOT NULL DEFAULT FALSE,
    abstain_reason TEXT,
    execution_time_ms INT NOT NULL,
    status_error TEXT,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Hybrid RAG Index Table (BM25 tsvector + Dense pgvector 384-dim)
CREATE TABLE silver_rag_chunks (
    chunk_id SERIAL PRIMARY KEY,
    doc_id VARCHAR(100) NOT NULL,
    source_type VARCHAR(30) NOT NULL CHECK (source_type IN ('news', 'regulator', 'train_policy')),
    topic_name VARCHAR(50) NOT NULL,
    chunk_strategy VARCHAR(30) NOT NULL DEFAULT 'fixed_256',
    chunk_text TEXT NOT NULL,
    tsv_content TSVECTOR GENERATED ALWAYS AS (to_tsvector('simple', COALESCE(chunk_text, ''))) STORED,
    embedding vector(384),
    doc_sha256 VARCHAR(64) NOT NULL,
    guideline_version VARCHAR(20) DEFAULT 'v1.0',
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_rag_tsv ON silver_rag_chunks USING GIN(tsv_content);
CREATE INDEX idx_rag_hnsw ON silver_rag_chunks USING hnsw (embedding vector_cosine_ops);

-- Tabel Karantina Data Quality (F-08) & Audit Log Keamanan (F-16)
CREATE TABLE silver_bad_records (
    bad_id BIGSERIAL PRIMARY KEY,
    pipeline_stage VARCHAR(50) NOT NULL,
    raw_payload JSONB NOT NULL,
    error_reason TEXT NOT NULL,
    detected_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE audit_access_log (
    audit_id BIGSERIAL PRIMARY KEY,
    actor_role VARCHAR(30) NOT NULL,
    endpoint_path VARCHAR(150) NOT NULL,
    http_status INT NOT NULL,
    client_ip VARCHAR(45),
    accessed_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- =========================================================================
-- 3. TUJUH SQL ANALYTICAL VIEWS (F-10)
-- =========================================================================

-- View 1: Weighted Sentiment Index Harian per Sub-Isu
CREATE OR REPLACE VIEW v_daily_wsi_by_topic AS
SELECT 
    f.date_key,
    d.full_date,
    t.topic_name,
    COUNT(f.news_id) AS total_articles,
    ROUND(
        SUM(f.sentiment_score * f.confidence_score * m.credibility_weight) / 
        NULLIF(SUM(m.credibility_weight), 0), 
        4
    ) AS weighted_sentiment_index,
    ROUND(AVG(f.sensationalism_score), 4) AS avg_clickbait_index
FROM fact_news_sentiment f
JOIN dim_date d ON f.date_key = d.date_key
JOIN dim_macro_topic t ON f.topic_id = t.topic_id
JOIN dim_media_source m ON f.source_id = m.source_id
WHERE f.quality_flag = 'PASSED'
GROUP BY f.date_key, d.full_date, t.topic_name;

-- View 2: Deteksi Market Trust Gap (Sentimen vs IHSG Riil)
CREATE OR REPLACE VIEW v_market_trust_gap_analysis AS
SELECT 
    w.date_key,
    w.full_date,
    w.weighted_sentiment_index,
    m.ihsg_close_price,
    m.ihsg_daily_return_pct,
    m.usd_idr_rate,
    ROUND((w.weighted_sentiment_index - (m.ihsg_daily_return_pct / 2.0)), 4) AS market_trust_gap,
    CASE 
        WHEN (w.weighted_sentiment_index > 0.35 AND m.ihsg_daily_return_pct < -1.0) THEN 'BULLISH_DIVERGENCE_ANOMALY'
        WHEN (w.weighted_sentiment_index < -0.35 AND m.ihsg_daily_return_pct > 1.0) THEN 'BEARISH_DIVERGENCE_ANOMALY'
        ELSE 'ALIGNED'
    END AS anomaly_flag
FROM v_daily_wsi_by_topic w
JOIN fact_macro_market m ON w.date_key = m.date_key
WHERE w.topic_name = 'PASAR_MODAL';

-- View 3: Peringkat Media Berdasarkan Tingkat Sensasionalisme / Clickbait
CREATE OR REPLACE VIEW v_top_sensational_media AS
SELECT 
    m.media_name,
    m.domain_name,
    m.media_tier,
    m.credibility_weight,
    COUNT(f.news_id) AS total_published,
    ROUND(AVG(f.sensationalism_score), 4) AS average_sensationalism_score,
    SUM(CASE WHEN f.is_sensational THEN 1 ELSE 0 END) AS clickbait_article_count
FROM fact_news_sentiment f
JOIN dim_media_source m ON f.source_id = m.source_id
GROUP BY m.media_name, m.domain_name, m.media_tier, m.credibility_weight
ORDER BY average_sensationalism_score DESC;

-- View 4: Stream Berita Terkini Beserta Skor IndoBERT ONNX
CREATE OR REPLACE VIEW v_realtime_stream_sentiment_feed AS
SELECT 
    f.news_id,
    f.publish_timestamp,
    m.media_name,
    t.topic_name,
    f.title_text,
    f.predicted_sentiment,
    f.confidence_score,
    f.primary_emotion,
    f.is_sensational
FROM fact_news_sentiment f
JOIN dim_media_source m ON f.source_id = m.source_id
JOIN dim_macro_topic t ON f.topic_id = t.topic_id
ORDER BY f.publish_timestamp DESC
LIMIT 50;

-- View 5: Divergensi Sentimen Regulator (BI/BPS) vs Media Publik
CREATE OR REPLACE VIEW v_regulator_vs_media_divergence AS
SELECT 
    f.date_key,
    d.full_date,
    ROUND(AVG(CASE WHEN m.media_tier = 'TIER_1_REGULATOR' THEN f.sentiment_score END), 4) AS regulator_sentiment,
    ROUND(AVG(CASE WHEN m.media_tier != 'TIER_1_REGULATOR' THEN f.sentiment_score END), 4) AS public_media_sentiment,
    ROUND(ABS(
        COALESCE(AVG(CASE WHEN m.media_tier = 'TIER_1_REGULATOR' THEN f.sentiment_score END), 0) - 
        COALESCE(AVG(CASE WHEN m.media_tier != 'TIER_1_REGULATOR' THEN f.sentiment_score END), 0)
    ), 4) AS divergence_score
FROM fact_news_sentiment f
JOIN dim_date d ON f.date_key = d.date_key
JOIN dim_media_source m ON f.source_id = m.source_id
GROUP BY f.date_key, d.full_date;

-- View 6: Audit Keputusan Penolakan (Abstain) & Ketidakpastian LLM
CREATE OR REPLACE VIEW v_llm_abstain_and_uncertainty_audit AS
SELECT 
    p.prediction_id,
    p.config_id,
    p.model_version,
    p.query_text,
    p.calibrated_uncertainty,
    p.is_abstain,
    p.abstain_reason,
    p.execution_time_ms,
    p.created_at
FROM fact_llm_predictions p
WHERE p.is_abstain = TRUE OR p.calibrated_uncertainty > 0.45
ORDER BY p.created_at DESC;

-- View 7: Ringkasan Kesehatan & Freshness Data Pipeline
CREATE OR REPLACE VIEW v_pipeline_dq_freshness_summary AS
SELECT 
    MAX(f.publish_timestamp) AS latest_data_ingested,
    EXTRACT(EPOCH FROM (NOW() - MAX(f.publish_timestamp)))::INT AS data_lag_seconds,
    COUNT(f.news_id) AS total_records_processed_24h,
    ROUND(SUM(CASE WHEN f.quality_flag = 'PASSED' THEN 1 ELSE 0 END) * 100.0 / NULLIF(COUNT(f.news_id), 0), 2) AS dq_pass_rate_pct
FROM fact_news_sentiment f
WHERE f.publish_timestamp >= NOW() - INTERVAL '24 HOURS';

-- =========================================================================
-- 4. TIGA ANALYTICAL DATA MARTS (GOLD LAYER MATERIALIZED VIEWS - F-06)
-- =========================================================================

CREATE MATERIALIZED VIEW mart_daily_weighted_sentiment AS
SELECT * FROM v_daily_wsi_by_topic;
CREATE UNIQUE INDEX idx_mart1_pk ON mart_daily_weighted_sentiment(date_key, topic_name);

CREATE MATERIALIZED VIEW mart_market_sentiment_correlation AS
SELECT * FROM v_market_trust_gap_analysis;
CREATE UNIQUE INDEX idx_mart2_pk ON mart_market_sentiment_correlation(date_key);

CREATE MATERIALIZED VIEW mart_media_credibility_audit AS
SELECT * FROM v_top_sensational_media;
CREATE UNIQUE INDEX idx_mart3_pk ON mart_media_credibility_audit(domain_name);