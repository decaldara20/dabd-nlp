import json
import os
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import psycopg2
from fastapi import Depends, FastAPI, Header, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from psycopg2.extras import RealDictCursor
from pydantic import BaseModel, Field

from src.rag.evidence_guard import analyze_with_evidence_rag
from src.rag.hybrid_retriever import HybridMacroRetriever
from src.rag.qa_synthesizer import synthesize_rag_answer

# ==========================================
# KONFIGURASI DATABASE & STATE SINGLETON
# ==========================================
_state: Dict[str, Any] = {"retriever": None, "lock": threading.Lock()}


def get_pg_connection(autocommit: bool = False):
    conn = psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "postgres"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        dbname=os.getenv("DW_MACRO_DB", "dw_macroekonomi"),
        user=os.getenv("POSTGRES_USER", "admin"),
        password=os.getenv("POSTGRES_PASSWORD", "admin"),
    )
    conn.autocommit = autocommit
    return conn


def get_retriever() -> HybridMacroRetriever:
    retriever: Optional[HybridMacroRetriever] = _state["retriever"]
    if retriever is None:
        conn = get_pg_connection(autocommit=True)
        retriever = HybridMacroRetriever(conn=conn)
        _state["retriever"] = retriever
    elif getattr(retriever, "conn", None) is None or retriever.conn.closed != 0:
        retriever.conn = get_pg_connection(autocommit=True)
    return retriever


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Muat model embedding MiniLM sekali saat startup agar respons API cepat (< 60 ms)
    get_retriever()
    yield
    ret = _state.get("retriever")
    if ret and getattr(ret, "conn", None) and ret.conn.closed == 0:
        ret.conn.close()


app = FastAPI(
    title="Macro-Platform v2 Serving API",
    description="Hybrid Medallion Data Warehouse + Evidence-Aware RAG & Q&A API untuk Dashboard Next.js",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3005",
        "http://127.0.0.1:3000",
        os.getenv("FRONTEND_ORIGIN", "http://localhost:3005"),
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# RBAC SECURITY (F-16)
# ==========================================
ROLE_LEVEL = {"viewer": 1, "operator": 2, "admin": 3}


def resolve_role(api_key: Optional[str]) -> Optional[str]:
    if not api_key:
        return None
    mapping = {
        os.getenv("API_KEY_ADMIN", ""): "admin",
        os.getenv("API_KEY_OPERATOR", ""): "operator",
        os.getenv("API_KEY_VIEWER", ""): "viewer",
    }
    return mapping.get(api_key.strip())


def require_role(min_role: str):
    def _checker(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")) -> str:
        role = resolve_role(x_api_key)
        if not role or ROLE_LEVEL[role] < ROLE_LEVEL[min_role]:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=f"Akses ditolak. Membutuhkan header X-API-Key minimal level '{min_role}'.",
            )
        return role

    return _checker


# ==========================================
# PYDANTIC SCHEMAS
# ==========================================
class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=4000, description="Teks berita atau pernyataan makroekonomi")
    persist_audit: bool = Field(default=True, description="Simpan hasil inferensi ke fact_llm_predictions")


class ChatQARequest(BaseModel):
    question: str = Field(..., min_length=5, max_length=1000, description="Pertanyaan makroekonomi Indonesia")
    top_k: int = Field(default=5, ge=1, le=10)
    force_extractive: bool = Field(default=False, description="Paksa mode ekstraktif CPU lokal")


# ==========================================
# HELPER PERSISTENSI AUDIT USE CASE B
# ==========================================
def _persist_single_prediction(pred: Dict[str, Any], latency_ms: float) -> Optional[str]:
    pred_id = str(uuid.uuid4())
    conn = get_pg_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT pg_get_constraintdef(c.oid)
                FROM pg_constraint c
                JOIN pg_class t ON c.conrelid = t.oid
                WHERE t.relname = 'fact_llm_predictions' AND c.contype = 'c'
                """
            )
            allowed_configs: List[str] = []
            for (cdef,) in cur.fetchall():
                if "config_id" in cdef:
                    allowed_configs.extend(re.findall(r"'([^']+)'", cdef))
            chosen_config = "B6" if "B6" in allowed_configs else (allowed_configs[-1] if allowed_configs else "B6")

            cur.execute(
                """
                SELECT column_name, data_type, is_nullable, column_default
                FROM information_schema.columns
                WHERE table_schema = 'public' AND table_name = 'fact_llm_predictions'
                ORDER BY ordinal_position
                """
            )
            schema = {
                r[0]: {"type": r[1], "nullable": r[2], "default": r[3]}
                for r in cur.fetchall()
            }

            target_cols, vals = [], []
            for col, info in schema.items():
                if info["default"] and ("nextval" in str(info["default"]) or "now()" in str(info["default"])):
                    continue
                if col == "prediction_id":
                    target_cols.append(col); vals.append(pred_id)
                elif col == "config_id":
                    target_cols.append(col); vals.append(chosen_config)
                elif col in {"model_name", "model_version"}:
                    target_cols.append(col); vals.append("B6_hybrid_rag_evidence_guard_v1")
                elif col == "prompt_version":
                    target_cols.append(col); vals.append("v1.0")
                elif col == "retriever_version":
                    target_cols.append(col); vals.append("hybrid_rrf_v1")
                elif col in {"sentiment", "predicted_sentiment"}:
                    target_cols.append(col); vals.append(pred["sentiment"])
                elif col == "primary_emotion":
                    target_cols.append(col); vals.append(pred["primary_emotion"])
                elif col in {"confidence", "confidence_score"}:
                    target_cols.append(col); vals.append(pred["confidence"])
                elif col == "rationale_spans":
                    target_cols.append(col); vals.append(json.dumps(pred["rationale_spans"], ensure_ascii=False))
                elif col == "guideline_version":
                    target_cols.append(col); vals.append("v1.0")
                elif col == "verdict":
                    target_cols.append(col); vals.append(pred["verdict"])
                elif col == "abstain_reason":
                    target_cols.append(col); vals.append(pred.get("abstain_reason"))
                elif col in {"execution_time_ms", "latency_ms"}:
                    target_cols.append(col); vals.append(int(round(latency_ms)))
                elif info["nullable"] == "NO" and info["default"] is None:
                    target_cols.append(col)
                    vals.append(pred["verdict"] == "ABSTAIN" if info["type"] == "boolean" else "v1.0")

            placeholders = ", ".join(["%s"] * len(target_cols))
            cur.execute(
                f"INSERT INTO fact_llm_predictions ({', '.join(target_cols)}) VALUES ({placeholders})",
                tuple(vals),
            )
        conn.commit()
        return pred_id
    except Exception:
        conn.rollback()
        return None
    finally:
        conn.close()


# ==========================================
# ENDPOINTS
# ==========================================
@app.get("/health", tags=["System"])
def health_check():
    conn = get_pg_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM fact_news_sentiment;")
            total_news = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM silver_rag_chunks;")
            total_chunks = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM fact_llm_predictions;")
            total_preds = cur.fetchone()[0]
    finally:
        conn.close()

    has_key = bool(os.getenv("LLM_API_KEY", "").strip())
    provider = os.getenv("LLM_PROVIDER", "gemini")
    return {
        "status": "healthy",
        "database": "connected",
        "counts": {
            "fact_news_sentiment": total_news,
            "silver_rag_chunks": total_chunks,
            "fact_llm_predictions": total_preds,
        },
        "qa_generator": {
            "active_mode": f"llm_api_{provider}" if has_key else "extractive_fallback",
            "fallback_enabled": True,
        },
    }


@app.get("/api/metrics/overview", tags=["Data Warehouse"])
def get_metrics_overview(
    days: int = Query(default=30, ge=1, le=365),
    _role: str = Depends(require_role("viewer")),
):
    conn = get_pg_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT * FROM mart_daily_weighted_sentiment
                ORDER BY date_key DESC, topic_name ASC
                LIMIT %s
                """,
                (days * 4,),
            )
            daily_sentiment = cur.fetchall()

            cur.execute(
                """
                SELECT * FROM mart_market_sentiment_correlation
                ORDER BY date_key DESC
                LIMIT %s
                """,
                (days,),
            )
            market_correlation = cur.fetchall()

            cur.execute(
                """
                SELECT * FROM mart_media_credibility_audit
                ORDER BY total_published DESC
                LIMIT 15
                """
            )
            media_audit = cur.fetchall()

            cur.execute(
                """
                SELECT
                    (SELECT COUNT(*) FROM fact_news_sentiment) AS total_articles,
                    (SELECT COUNT(*) FROM silver_rag_chunks) AS total_rag_chunks,
                    (SELECT COUNT(*) FROM fact_llm_predictions) AS total_llm_audits
                """
            )
            kpis = cur.fetchone()
    finally:
        conn.close()

    return {
        "kpis": kpis,
        "daily_weighted_sentiment": daily_sentiment,
        "market_sentiment_correlation": market_correlation,
        "media_credibility_audit": media_audit,
    }


@app.get("/api/metrics/recent-news", tags=["Data Warehouse"])
def get_recent_news(
    limit: int = Query(default=20, ge=1, le=100),
    topic: Optional[str] = Query(default=None),
    _role: str = Depends(require_role("viewer")),
):
    conn = get_pg_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            if topic:
                cur.execute(
                    """
                    SELECT f.*, m.media_name, m.domain_name, m.media_tier, t.topic_name
                    FROM fact_news_sentiment f
                    JOIN dim_media_source m ON f.source_id = m.source_id
                    JOIN dim_macro_topic t ON f.topic_id = t.topic_id
                    WHERE UPPER(t.topic_name) = UPPER(%s)
                    ORDER BY f.publish_timestamp DESC
                    LIMIT %s
                    """,
                    (topic, limit),
                )
            else:
                cur.execute(
                    """
                    SELECT f.*, m.media_name, m.domain_name, m.media_tier, t.topic_name
                    FROM fact_news_sentiment f
                    JOIN dim_media_source m ON f.source_id = m.source_id
                    JOIN dim_macro_topic t ON f.topic_id = t.topic_id
                    ORDER BY f.publish_timestamp DESC
                    LIMIT %s
                    """,
                    (limit,),
                )
            rows = cur.fetchall()
    finally:
        conn.close()
    return {"count": len(rows), "items": rows}


@app.get("/api/predictions", tags=["Use Case B Audit"])
def get_llm_predictions(
    limit: int = Query(default=25, ge=1, le=100),
    _role: str = Depends(require_role("viewer")),
):
    conn = get_pg_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT * FROM fact_llm_predictions LIMIT %s", (limit,))
            rows = cur.fetchall()
    finally:
        conn.close()
    return {"count": len(rows), "items": rows}


@app.post("/api/analyze", tags=["Use Case B NLP"])
def analyze_macro_sentiment(
    req: AnalyzeRequest,
    role: str = Depends(require_role("operator")),
):
    t0 = time.perf_counter()
    with _state["lock"]:
        retriever = get_retriever()
        bundle = retriever.retrieve_grounded_bundle(req.text)
        result = analyze_with_evidence_rag(req.text, bundle)
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    audit_id = _persist_single_prediction(result, latency_ms) if req.persist_audit else None
    policy_refs = [
        {"doc_id": p.get("doc_id"), "topic_name": p.get("topic_name")}
        for p in bundle.get("policy_rules", [])[:3]
    ]
    raw_facts = bundle.get("fact_context") or bundle.get("evidence_chunks") or bundle.get("facts") or []
    fact_refs = [
        {
            "doc_id": f.get("doc_id"),
            "source_type": f.get("source_type"),
            "topic_name": f.get("topic_name"),
            "snippet": str(f.get("chunk_text") or f.get("content_text") or f.get("text") or f.get("content") or "")[:240],
        }
        for f in raw_facts[:3]
    ]

    return {
        "audit_prediction_id": audit_id,
        "requested_by_role": role,
        "result": result,
        "retrieved_policy_refs": policy_refs,
        "retrieved_fact_refs": fact_refs,
        "latency_ms": latency_ms,
    }


@app.post("/api/chat-qa", tags=["Hybrid RAG Q&A"])
def chat_rag_qa(
    req: ChatQARequest,
    role: str = Depends(require_role("viewer")),
):
    with _state["lock"]:
        retriever = get_retriever()
        response = synthesize_rag_answer(
            question=req.question,
            retriever=retriever,
            top_k=req.top_k,
            force_extractive=req.force_extractive,
        )
    response["requested_by_role"] = role
    return response