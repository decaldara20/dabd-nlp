from __future__ import annotations

from datetime import datetime
import hashlib
from typing import List, Literal, Optional, Union
from pydantic import BaseModel, Field


class RawNewsEvent(BaseModel):
    event_id: str
    event_time: datetime
    ingest_time: datetime
    payload_version: str = "v1.0"
    raw_url: str
    title: str = Field(..., min_length=5)
    raw_content: str = ""
    keyword_query: str = ""


class SilverNewsRecord(BaseModel):
    event_id: str
    title_hash: str
    url_canonical: str
    source_domain: str
    topic_name: Literal["MONETER", "FISKAL", "PASAR_MODAL", "SEKTOR_RIIL"]
    title_clean: str = Field(..., min_length=8)
    lead_paragraph: str = Field(..., min_length=15)
    publish_timestamp: datetime
    ingest_timestamp: datetime
    pipeline_channel: Literal["STREAM", "BATCH"] = "STREAM"
    raw_batch_id: Optional[str] = None

    @staticmethod
    def compute_title_hash(title: str, pub_ts: Union[str, datetime]) -> str:
        if isinstance(pub_ts, datetime):
            date_part = pub_ts.strftime("%Y-%m-%d")
        else:
            date_part = str(pub_ts)[:10]
        normalized = f"{title.strip().lower()}|{date_part}"
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class EvidenceSentimentResponse(BaseModel):
    sentiment: Literal["POSITIF", "NEGATIF", "NETRAL", "AMBIGU"]
    primary_emotion: Literal["OPTIMISME", "KEPUASAN", "NETRAL", "KEKHAWATIRAN", "KECEWA"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    rationale_spans: List[str] = Field(default_factory=list)
    guideline_version: str = "v1.0"
    verdict: Literal["ANSWERED", "ABSTAIN"] = "ANSWERED"
    abstain_reason: Optional[str] = None