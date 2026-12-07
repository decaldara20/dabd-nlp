import re
import io
import json
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List

import pandas as pd
import psycopg2
from psycopg2.extras import execute_values
from confluent_kafka import Consumer, Producer
from minio import Minio

from src.governance.quality_gate import DataQualityGate
from src.governance.schemas import SilverNewsRecord
from src.ingestion.extractor import (
    calculate_clickbait_index,
    classify_macro_topic,
    clean_html_text,
    extract_clean_article,
    resolve_actual_source,
)
from src.ml.indobert_onnx import IndoBertOnnxScorer
from src.observability.logger import get_structured_logger

logger = get_structured_logger("macro-stream-consumer")

TIER2_FINANCIAL_DOMAINS = {
    "cnbcindonesia.com",
    "kontan.co.id",
    "bisnis.com",
    "investor.id",
    "bloombergtechnoz.com",
    "katadata.co.id",
    "antaranews.com",
    "idxchannel.com",
    "id.investing.com",
}


def get_pg_connection():
    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "postgres"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        dbname=os.getenv("DW_MACRO_DB", "dw_macroekonomi"),
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
    )


def write_silver_parquet(s3_client: Minio, records: List[SilverNewsRecord], run_id: str) -> None:
    """Menyimpan data valid ke Silver Layer dalam format Apache Parquet terpartisi (F-06, F-07)."""
    df = pd.DataFrame([r.model_dump(mode="json") for r in records])
    for topic, group_df in df.groupby("topic_name"):
        now = datetime.now(timezone.utc)
        parquet_key = (
            f"news/topic={topic}/year={now.strftime('%Y')}/"
            f"month={now.strftime('%m')}/day={now.strftime('%d')}/{run_id}.parquet"
        )
        buf = io.BytesIO()
        group_df.to_parquet(buf, engine="pyarrow", compression="snappy", index=False)
        buf.seek(0)
        s3_client.put_object(
            bucket_name="macro-silver",
            object_name=parquet_key,
            data=buf,
            length=buf.getbuffer().nbytes,
            content_type="application/octet-stream",
        )


def _register_new_media_domains(cur, valid_records: List[SilverNewsRecord]) -> Dict[str, int]:
    """Mendaftarkan domain penerbit baru ke dim_media_source sesuai constraint tabel aktual."""
    cur.execute(
        """
        SELECT pg_get_constraintdef(c.oid)
        FROM pg_constraint c
        JOIN pg_class t ON c.conrelid = t.oid
        WHERE t.relname = 'dim_media_source' AND c.contype = 'c'
        """
    )
    allowed_tiers: List[str] = []
    for (cdef,) in cur.fetchall():
        if "media_tier" in cdef:
            allowed_tiers.extend(re.findall(r"'([^']+)'", cdef))

    if not allowed_tiers:
        cur.execute("SELECT DISTINCT media_tier FROM dim_media_source WHERE media_tier IS NOT NULL")
        allowed_tiers = [r[0] for r in cur.fetchall()]

    tier2_val = next((t for t in allowed_tiers if "2" in t), allowed_tiers[0] if allowed_tiers else "TIER_2")
    tier3_val = next((t for t in allowed_tiers if "3" in t), allowed_tiers[-1] if allowed_tiers else "TIER_3")

    cur.execute("SELECT domain_name, source_id FROM dim_media_source")
    source_map = dict(cur.fetchall())

    for rec in valid_records:
        dom = rec.source_domain
        if not dom or dom in source_map or dom == "default_unknown":
            continue

        is_fin = dom in TIER2_FINANCIAL_DOMAINS
        tier_val = tier2_val if is_fin else tier3_val
        weight_val = 1.15 if is_fin else 0.75

        cur.execute(
            """
            INSERT INTO dim_media_source (domain_name, media_name, media_tier, credibility_weight)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (domain_name) DO NOTHING
            """,
            (dom, dom.upper(), tier_val, weight_val),
        )
        source_map[dom] = -1

    cur.execute("SELECT domain_name, source_id FROM dim_media_source")
    return dict(cur.fetchall())


def upsert_gold_and_bad_records(
    conn,
    valid_records: List[SilverNewsRecord],
    ml_outputs: List[Dict[str, Any]],
    rejected_records: List[Dict[str, Any]],
) -> None:
    with conn.cursor() as cur:
        if rejected_records:
            bad_rows = [
                ("STREAM_QUALITY_GATE", json.dumps(item["raw_payload"], default=str), item["error_reason"])
                for item in rejected_records
            ]
            execute_values(
                cur,
                "INSERT INTO silver_bad_records (pipeline_stage, raw_payload, error_reason) VALUES %s",
                bad_rows,
            )

        if not valid_records:
            conn.commit()
            return

        source_map = _register_new_media_domains(cur, valid_records)
        default_source_id = source_map.get("default_unknown", 1)

        cur.execute("SELECT topic_name, topic_id FROM dim_macro_topic")
        topic_map = dict(cur.fetchall())

        upsert_rows = []
        for rec, ml in zip(valid_records, ml_outputs):
            date_key = int(rec.publish_timestamp.strftime("%Y%m%d"))
            source_id = source_map.get(rec.source_domain, default_source_id)
            topic_id = topic_map.get(rec.topic_name, 3)
            cb_score, is_sens = calculate_clickbait_index(rec.title_clean, rec.lead_paragraph)

            upsert_rows.append((
                rec.event_id,
                date_key,
                source_id,
                topic_id,
                rec.title_hash,
                rec.url_canonical,
                rec.title_clean,
                rec.lead_paragraph,
                ml["predicted_sentiment"],
                ml["sentiment_score"],
                ml["confidence_score"],
                ml["primary_emotion"],
                cb_score,
                is_sens,
                rec.pipeline_channel,
                ml["model_version"],
                "PASSED",
                rec.raw_batch_id,
                rec.publish_timestamp,
                rec.ingest_timestamp,
            ))

        execute_values(
            cur,
            """
            INSERT INTO fact_news_sentiment (
                event_id, date_key, source_id, topic_id, title_hash, url_canonical,
                title_text, lead_paragraph, predicted_sentiment, sentiment_score,
                confidence_score, primary_emotion, sensationalism_score, is_sensational,
                pipeline_channel, model_version, quality_flag, raw_batch_id,
                publish_timestamp, ingest_timestamp
            ) VALUES %s
            ON CONFLICT (date_key, title_hash) DO UPDATE SET
                source_id = EXCLUDED.source_id,
                title_text = EXCLUDED.title_text,
                lead_paragraph = EXCLUDED.lead_paragraph,
                predicted_sentiment = EXCLUDED.predicted_sentiment,
                sentiment_score = EXCLUDED.sentiment_score,
                confidence_score = EXCLUDED.confidence_score,
                primary_emotion = EXCLUDED.primary_emotion,
                model_version = EXCLUDED.model_version,
                processed_timestamp = CURRENT_TIMESTAMP
            """,
            upsert_rows,
        )
    conn.commit()


def main() -> None:
    bootstrap = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:29092")
    s3_endpoint = os.getenv("S3_ENDPOINT", "minio:9000")

    s3_client = Minio(
        s3_endpoint,
        access_key=os.environ["MINIO_ROOT_USER"],
        secret_key=os.environ["MINIO_ROOT_PASSWORD"],
        secure=False,
    )
    consumer = Consumer({
        "bootstrap.servers": bootstrap,
        "group.id": "macro_silver_gold_consumer_v1",
        "auto.offset.reset": "earliest",
        "enable.auto.commit": False,
    })
    dlq_producer = Producer({"bootstrap.servers": bootstrap})
    consumer.subscribe(["raw_news_stream"])

    quality_gate = DataQualityGate(min_pass_ratio=0.80)
    scorer = IndoBertOnnxScorer()
    conn = get_pg_connection()

    logger.info(
        f"Kafka Stream Consumer aktif dengan model: {scorer.model_version}",
        extra={"run_id": "startup"},
    )

    while True:
        msgs = consumer.consume(num_messages=20, timeout=5.0)
        if not msgs:
            continue

        run_id = f"microbatch_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
        candidate_records = []
        malformed_items = []

        for m in msgs:
            if m.error():
                continue
            try:
                raw_obj = json.loads(m.value().decode("utf-8"))
                raw_title = raw_obj.get("title", "")
                title_clean = clean_html_text(raw_title)
                canonical_url, domain = resolve_actual_source(raw_obj.get("raw_url", ""), raw_title)
                clean_lead = extract_clean_article(canonical_url, raw_obj.get("raw_content", ""))
                pub_ts = raw_obj.get("event_time", datetime.now(timezone.utc).isoformat())
                topic_name = classify_macro_topic(f"{title_clean} {clean_lead}")

                candidate_records.append({
                    "event_id": raw_obj.get("event_id", uuid.uuid4().hex[:16]),
                    "title_hash": SilverNewsRecord.compute_title_hash(title_clean, pub_ts),
                    "url_canonical": canonical_url,
                    "source_domain": domain,
                    "topic_name": topic_name,
                    "title_clean": title_clean,
                    "lead_paragraph": clean_lead,
                    "publish_timestamp": pub_ts,
                    "ingest_timestamp": raw_obj.get("ingest_time", datetime.now(timezone.utc).isoformat()),
                    "pipeline_channel": "STREAM",
                    "raw_batch_id": raw_obj.get("raw_batch_id"),
                })
            except Exception as exc:
                malformed_items.append({"raw_payload": {"raw_bytes": str(m.value()[:300])}, "error_reason": str(exc)})

        valid_records, rejected_records, dq_report = quality_gate.evaluate_batch(candidate_records)
        all_rejected = malformed_items + rejected_records

        for bad in all_rejected:
            dlq_producer.produce(
                topic="macro_news_dlq",
                value=json.dumps(bad, default=str, ensure_ascii=False).encode("utf-8"),
            )
        dlq_producer.flush(timeout=5.0)

        ml_outputs = []
        if valid_records:
            write_silver_parquet(s3_client, valid_records, run_id)
            texts_to_score = [f"{r.title_clean}. {r.lead_paragraph}" for r in valid_records]
            ml_outputs = scorer.predict_batch(texts_to_score)

            for r, ml in zip(valid_records, ml_outputs):
                silver_msg = {**r.model_dump(mode="json"), **ml}
                dlq_producer.produce(
                    topic="silver_news_stream",
                    key=r.title_hash.encode("utf-8"),
                    value=json.dumps(silver_msg, ensure_ascii=False).encode("utf-8"),
                )
            dlq_producer.flush(timeout=5.0)

        try:
            upsert_gold_and_bad_records(conn, valid_records, ml_outputs, all_rejected)
        except psycopg2.OperationalError:
            conn = get_pg_connection()
            upsert_gold_and_bad_records(conn, valid_records, ml_outputs, all_rejected)

        consumer.commit(asynchronous=False)
        logger.info(
            "Micro-batch selesai diproses ke Silver Parquet & Gold DW.",
            extra={"run_id": run_id, "extra_fields": dq_report},
        )


if __name__ == "__main__":
    main()