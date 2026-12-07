from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import os
import sys

sys.path.insert(0, "/opt/airflow")

from airflow import DAG
from airflow.operators.python import PythonOperator
import feedparser
import httpx
import pandas as pd
import psycopg2
from minio import Minio

from src.governance.quality_gate import mask_pii_indonesia
from src.ingestion.extractor import classify_macro_topic, extract_clean_article
from src.ml.indobert_onnx import IndoBertOnnxScorer


def _get_s3():
    return Minio(
        os.getenv("S3_ENDPOINT", "minio:9000"),
        access_key=os.environ["MINIO_ROOT_USER"],
        secret_key=os.environ["MINIO_ROOT_PASSWORD"],
        secure=False,
    )


def _get_pg():
    return psycopg2.connect(
        host="postgres",
        port=5432,
        dbname=os.getenv("DW_MACRO_DB", "dw_macroekonomi"),
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
    )


def _fetch_yahoo_closes(symbol: str, start_dt: datetime, end_dt: datetime):
    """Mengambil harga penutupan harian langsung dari Yahoo Finance Chart API (kompatibel Python 3.8)."""
    period1 = int(start_dt.replace(tzinfo=timezone.utc).timestamp())
    period2 = int(end_dt.replace(tzinfo=timezone.utc).timestamp())
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    params = {"period1": period1, "period2": period2, "interval": "1d"}
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

    with httpx.Client(timeout=15.0, headers=headers) as client:
        resp = client.get(url, params=params)
        resp.raise_for_status()
        payload = resp.json()

    result = payload["chart"]["result"][0]
    meta = result.get("meta", {})
    raw_closes = result["indicators"]["quote"][0].get("close", [])
    closes = [float(c) for c in raw_closes if c is not None]
    return closes, meta


def task_ingest_market_yfinance(**context):
    ds_str = context["ds"]  # Format YYYY-MM-DD (mendukung backfill F-03)
    target_date = datetime.strptime(ds_str, "%Y-%m-%d")
    start_dt = target_date - timedelta(days=7)
    end_dt = target_date + timedelta(days=1)
    batch_id = f"batch_market_{ds_str}"

    ihsg_closes, ihsg_meta = _fetch_yahoo_closes("%5EJKSE", start_dt, end_dt)
    if not ihsg_closes:
        raise ValueError(f"Data IHSG kosong untuk rentang {start_dt.date()} s/d {end_dt.date()}")

    latest_close = ihsg_closes[-1]
    prev_close = (
        ihsg_closes[-2]
        if len(ihsg_closes) > 1
        else float(ihsg_meta.get("chartPreviousClose", latest_close))
    )
    daily_return_pct = round(((latest_close - prev_close) / prev_close) * 100.0, 3) if prev_close else 0.0

    usd_closes, usd_meta = _fetch_yahoo_closes("IDR=X", start_dt, end_dt)
    if usd_closes:
        usd_rate = usd_closes[-1]
    else:
        usd_rate = float(usd_meta.get("regularMarketPrice", 15850.00))

    record = {
        "date_key": int(target_date.strftime("%Y%m%d")),
        "full_date": ds_str,
        "ihsg_close_price": round(latest_close, 2),
        "ihsg_daily_return_pct": daily_return_pct,
        "usd_idr_rate": round(usd_rate, 2),
        "source_origin": "yahoo_finance_api",
        "batch_id": batch_id,
    }

    # 1. Bronze CSV
    s3 = _get_s3()
    df = pd.DataFrame([record])
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    s3.put_object(
        "macro-bronze",
        f"market/{target_date.strftime('%Y/%m')}/{batch_id}.csv",
        io.BytesIO(csv_bytes),
        len(csv_bytes),
        content_type="text/csv",
    )

    # 2. Silver Parquet
    pq_buf = io.BytesIO()
    df.to_parquet(pq_buf, engine="pyarrow", compression="snappy", index=False)
    pq_buf.seek(0)
    s3.put_object(
        "macro-silver",
        f"market/year={target_date.strftime('%Y')}/{batch_id}.parquet",
        pq_buf,
        pq_buf.getbuffer().nbytes,
    )

    # 3. Gold Idempotent UPSERT
    conn = _get_pg()
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO fact_macro_market (
                date_key, ihsg_close_price, ihsg_daily_return_pct, usd_idr_rate, source_origin, batch_id
            ) VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (date_key) DO UPDATE SET
                ihsg_close_price = EXCLUDED.ihsg_close_price,
                ihsg_daily_return_pct = EXCLUDED.ihsg_daily_return_pct,
                usd_idr_rate = EXCLUDED.usd_idr_rate,
                batch_id = EXCLUDED.batch_id,
                updated_at = CURRENT_TIMESTAMP
            """,
            (
                record["date_key"],
                record["ihsg_close_price"],
                record["ihsg_daily_return_pct"],
                record["usd_idr_rate"],
                record["source_origin"],
                record["batch_id"],
            ),
        )
    conn.commit()
    conn.close()


def task_ingest_regulator_releases(**context):
    ds_str = context["ds"]
    batch_id = f"batch_regulator_{ds_str}"
    s3 = _get_s3()
    conn = _get_pg()
    scorer = IndoBertOnnxScorer()

    regulator_feeds = [
        ("bi.go.id", "https://news.google.com/rss/search?q=site:bi.go.id+siaran+pers&hl=id&gl=ID&ceid=ID:id"),
        ("bps.go.id", "https://news.google.com/rss/search?q=site:bps.go.id+inflasi+ekonomi&hl=id&gl=ID&ceid=ID:id"),
        ("kemenkeu.go.id", "https://news.google.com/rss/search?q=site:kemenkeu.go.id+APBN+fiskal&hl=id&gl=ID&ceid=ID:id"),
    ]

    raw_docs = []
    silver_rows = []
    for domain, feed_url in regulator_feeds:
        feed = feedparser.parse(feed_url)
        for entry in feed.entries[:5]:
            title = mask_pii_indonesia(getattr(entry, "title", "").strip())
            link = getattr(entry, "link", "").strip()
            if not title or not link:
                continue
            lead = mask_pii_indonesia(extract_clean_article(link, getattr(entry, "summary", "")))
            if len(lead) < 30:
                lead = title
            title_hash = hashlib.sha256(f"{title.lower()}|{ds_str}".encode("utf-8")).hexdigest()
            topic_name = classify_macro_topic(f"{title} {lead}")

            raw_docs.append({"domain": domain, "title": title, "url": link, "lead": lead, "batch_id": batch_id})
            silver_rows.append({
                "event_id": title_hash[:32],
                "date_key": int(ds_str.replace("-", "")),
                "domain": domain,
                "topic_name": topic_name,
                "title_hash": title_hash,
                "url_canonical": link,
                "title_text": title,
                "lead_paragraph": lead,
                "batch_id": batch_id,
            })

    if raw_docs:
        raw_bytes = json.dumps(raw_docs, ensure_ascii=False, indent=2).encode("utf-8")
        s3.put_object(
            "macro-bronze",
            f"regulator/{ds_str[:4]}/{batch_id}.json",
            io.BytesIO(raw_bytes),
            len(raw_bytes),
            content_type="application/json",
        )

    if silver_rows:
        df = pd.DataFrame(silver_rows)
        pq_buf = io.BytesIO()
        df.to_parquet(pq_buf, engine="pyarrow", compression="snappy", index=False)
        pq_buf.seek(0)
        s3.put_object(
            "macro-silver",
            f"regulator/year={ds_str[:4]}/{batch_id}.parquet",
            pq_buf,
            pq_buf.getbuffer().nbytes,
        )

        ml_preds = scorer.predict_batch([f"{r['title_text']}. {r['lead_paragraph']}" for r in silver_rows])
        with conn.cursor() as cur:
            cur.execute("SELECT domain_name, source_id FROM dim_media_source")
            source_map = dict(cur.fetchall())
            cur.execute("SELECT topic_name, topic_id FROM dim_macro_topic")
            topic_map = dict(cur.fetchall())

            for r, ml in zip(silver_rows, ml_preds):
                cur.execute(
                    """
                    INSERT INTO fact_news_sentiment (
                        event_id, date_key, source_id, topic_id, title_hash, url_canonical,
                        title_text, lead_paragraph, predicted_sentiment, sentiment_score,
                        confidence_score, primary_emotion, sensationalism_score, is_sensational,
                        pipeline_channel, model_version, quality_flag, raw_batch_id, publish_timestamp
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 0.000, FALSE, 'BATCH', %s, 'PASSED', %s, %s)
                    ON CONFLICT (date_key, title_hash) DO UPDATE SET
                        predicted_sentiment = EXCLUDED.predicted_sentiment,
                        sentiment_score = EXCLUDED.sentiment_score,
                        processed_timestamp = CURRENT_TIMESTAMP
                    """,
                    (
                        r["event_id"],
                        r["date_key"],
                        source_map.get(r["domain"], 1),
                        topic_map.get(r["topic_name"], 1),
                        r["title_hash"],
                        r["url_canonical"],
                        r["title_text"],
                        r["lead_paragraph"],
                        ml["predicted_sentiment"],
                        ml["sentiment_score"],
                        ml["confidence_score"],
                        ml["primary_emotion"],
                        ml["model_version"],
                        r["batch_id"],
                        datetime.strptime(ds_str, "%Y-%m-%d").replace(tzinfo=timezone.utc),
                    ),
                )
        conn.commit()
    conn.close()


def task_refresh_gold_marts():
    conn = _get_pg()
    marts = [
        "mart_daily_weighted_sentiment",
        "mart_market_sentiment_correlation",
        "mart_media_credibility_audit",
    ]
    with conn.cursor() as cur:
        for mart in marts:
            cur.execute(f"REFRESH MATERIALIZED VIEW {mart};")
    conn.commit()
    conn.close()


default_args = {
    "owner": "Kunto Rossindu Hidayattullah",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=1),
}

with DAG(
    dag_id="macro_daily_batch_and_marts",
    default_args=default_args,
    description="Batch Ingestion Regulator (BI/BPS/Kemenkeu), Market (Yahoo API), & Gold Marts Refresh",
    schedule="0 10 * * *",
    start_date=datetime(2026, 11, 20),
    catchup=False,
    tags=["dabd", "medallion", "gold-marts"],
) as dag:
    t1_market = PythonOperator(
        task_id="ingest_market_yfinance",
        python_callable=task_ingest_market_yfinance,
    )

    t2_regulator = PythonOperator(
        task_id="ingest_regulator_releases",
        python_callable=task_ingest_regulator_releases,
    )

    t3_refresh = PythonOperator(
        task_id="refresh_gold_marts",
        python_callable=task_refresh_gold_marts,
    )

    [t1_market, t2_regulator] >> t3_refresh