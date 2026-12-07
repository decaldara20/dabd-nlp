import hashlib
import io
import json
import os
import time
import uuid
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus

import feedparser
from confluent_kafka import Producer
from minio import Minio

from src.governance.schemas import RawNewsEvent
from src.observability.logger import get_structured_logger

logger = get_structured_logger("macro-stream-producer")

MACRO_QUERIES = [
    "IHSG bursa saham Indonesia",
    "Suku bunga BI Rate Bank Indonesia",
    "Inflasi BPS ekonomi Indonesia",
    "APBN pajak PPN Kemenkeu",
]


def parse_pub_date(entry) -> datetime:
    if hasattr(entry, "published") and entry.published:
        try:
            dt = parsedate_to_datetime(entry.published)
            return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except Exception:
            pass
    return datetime.now(timezone.utc)


def run_producer_cycle(s3_client: Minio, producer: Producer, seen_urls: set) -> int:
    run_id = f"stream_batch_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    raw_batch_records = []
    published_count = 0

    for kw in MACRO_QUERIES:
        encoded_kw = quote_plus(kw)
        rss_urls = [
            f"https://news.google.com/rss/search?q={encoded_kw}&hl=id&gl=ID&ceid=ID:id",
            f"https://www.bing.com/news/search?q={encoded_kw}&format=rss&mkt=id-ID",
        ]
        for rss_url in rss_urls:
            feed = feedparser.parse(rss_url)
            for entry in feed.entries[:10]:
                link = getattr(entry, "link", "").strip()
                title = getattr(entry, "title", "").strip()
                if not link or not title or link in seen_urls:
                    continue

                seen_urls.add(link)
                event_id = hashlib.sha256(link.encode("utf-8")).hexdigest()[:32]
                event = RawNewsEvent(
                    event_id=event_id,
                    event_time=parse_pub_date(entry),
                    ingest_time=datetime.now(timezone.utc),
                    payload_version="v1.0",
                    raw_url=link,
                    title=title,
                    raw_content=getattr(entry, "summary", ""),
                    keyword_query=kw,
                )
                payload_dict = event.model_dump(mode="json")
                payload_dict["raw_batch_id"] = run_id
                raw_batch_records.append(payload_dict)

                producer.produce(
                    topic="raw_news_stream",
                    key=event.event_id.encode("utf-8"),
                    value=json.dumps(payload_dict, ensure_ascii=False).encode("utf-8"),
                )
                published_count += 1

    producer.flush(timeout=10.0)

    # Simpan arsip mentah batch ke Bronze Layer (F-06)
    if raw_batch_records:
        now = datetime.now(timezone.utc)
        bronze_key = f"rss/{now.strftime('%Y/%m/%d')}/{run_id}.json"
        raw_bytes = json.dumps(raw_batch_records, ensure_ascii=False, indent=2).encode("utf-8")
        s3_client.put_object(
            bucket_name="macro-bronze",
            object_name=bronze_key,
            data=io.BytesIO(raw_bytes),
            length=len(raw_bytes),
            content_type="application/json",
        )

    logger.info(
        f"Siklus RSS selesai: {published_count} event dikirim ke Kafka & Bronze.",
        extra={"run_id": run_id, "extra_fields": {"published_count": published_count}},
    )
    return published_count


def main() -> None:
    bootstrap = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:29092")
    s3_endpoint = os.getenv("S3_ENDPOINT", "minio:9000")
    poll_interval = int(os.getenv("PRODUCER_POLL_SECONDS", "300"))

    s3_client = Minio(
        s3_endpoint,
        access_key=os.environ["MINIO_ROOT_USER"],
        secret_key=os.environ["MINIO_ROOT_PASSWORD"],
        secure=False,
    )
    producer = Producer({"bootstrap.servers": bootstrap, "acks": "all", "retries": 5})
    seen_urls = set()

    logger.info("Kafka Stream Producer aktif.", extra={"run_id": "startup"})
    while True:
        try:
            run_producer_cycle(s3_client, producer, seen_urls)
            if len(seen_urls) > 5000:
                seen_urls.clear()
        except Exception as exc:
            logger.error(f"Gagal menjalankan siklus producer: {exc}", extra={"run_id": "loop_error"})
        time.sleep(poll_interval)


if __name__ == "__main__":
    main()