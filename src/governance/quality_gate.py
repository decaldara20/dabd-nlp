from __future__ import annotations

from datetime import datetime, timedelta, timezone
import re
from typing import Any, Dict, List, Set, Tuple

from pydantic import ValidationError
from src.governance.schemas import SilverNewsRecord


NIK_PATTERN = re.compile(r"\b\d{16}\b")
PHONE_PATTERN = re.compile(r"(\+62|62|0)8[1-9][0-9]{6,10}\b")
EMAIL_PATTERN = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")


def mask_pii_indonesia(text: str) -> str:
    """Menyensor NIK 16 digit, nomor HP Indonesia, dan alamat email."""
    if not text:
        return ""
    masked = NIK_PATTERN.sub("[REDACTED_NIK]", text)
    masked = PHONE_PATTERN.sub("[REDACTED_PHONE]", masked)
    masked = EMAIL_PATTERN.sub("[REDACTED_EMAIL]", masked)
    return masked


class DataQualityGate:
    """Gerbang kualitas data sebelum masuk ke Silver Parquet & Gold DW (F-05, F-08)."""

    def __init__(self, max_lag_hours: int = 48, min_pass_ratio: float = 0.80):
        self.max_lag_hours = max_lag_hours
        self.min_pass_ratio = min_pass_ratio
        self._seen_hashes: Set[str] = set()

    def evaluate_batch(
        self, candidate_records: List[Dict[str, Any]]
    ) -> Tuple[List[SilverNewsRecord], List[Dict[str, Any]], Dict[str, Any]]:
        valid: List[SilverNewsRecord] = []
        rejected: List[Dict[str, Any]] = []
        now_utc = datetime.now(timezone.utc)
        cutoff_time = now_utc - timedelta(hours=self.max_lag_hours)

        for raw in candidate_records:
            try:
                sanitized = dict(raw)
                sanitized["title_clean"] = mask_pii_indonesia(sanitized.get("title_clean", ""))
                lead_clean = mask_pii_indonesia(sanitized.get("lead_paragraph", ""))
                if len(lead_clean.strip()) < 15:
                    lead_clean = sanitized["title_clean"]
                sanitized["lead_paragraph"] = lead_clean

                record = SilverNewsRecord(**sanitized)

                pub_utc = (
                    record.publish_timestamp.astimezone(timezone.utc)
                    if record.publish_timestamp.tzinfo
                    else record.publish_timestamp.replace(tzinfo=timezone.utc)
                )
                if pub_utc < cutoff_time:
                    rejected.append(
                        {
                            "raw_payload": raw,
                            "error_reason": f"WATERMARK_EXPIRED: publish_timestamp {pub_utc.isoformat()} > {self.max_lag_hours}h",
                        }
                    )
                    continue

                if record.title_hash in self._seen_hashes:
                    rejected.append(
                        {
                            "raw_payload": raw,
                            "error_reason": f"DUPLICATE_HASH: {record.title_hash[:16]}",
                        }
                    )
                    continue

                self._seen_hashes.add(record.title_hash)
                if len(self._seen_hashes) > 10000:
                    self._seen_hashes.clear()

                valid.append(record)
            except ValidationError as exc:
                rejected.append(
                    {
                        "raw_payload": raw,
                        "error_reason": f"SCHEMA_VALIDATION_ERROR: {exc.errors()[0]['msg']}",
                    }
                )
            except Exception as exc:
                rejected.append(
                    {
                        "raw_payload": raw,
                        "error_reason": f"UNEXPECTED_DQ_ERROR: {str(exc)}",
                    }
                )

        total = len(candidate_records)
        pass_ratio = round(len(valid) / total, 3) if total > 0 else 1.0
        dq_report = {
            "total_records": total,
            "valid_records": len(valid),
            "rejected_records": len(rejected),
            "pass_ratio": pass_ratio,
            "sla_met": pass_ratio >= self.min_pass_ratio,
        }
        return valid, rejected, dq_report