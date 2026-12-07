import os
import re
import time
from typing import Any, Dict, List, Optional

import httpx

from src.rag.evidence_guard import analyze_with_evidence_rag

SYSTEM_PROMPT_ID = (
    "Anda adalah analis makroekonomi Indonesia untuk platform Macro-Platform v2. "
    "Jawab pertanyaan pengguna HANYA berdasarkan data Gold Data Warehouse dan potongan dokumen berita/regulator berikut. "
    "Setiap klaim atau angka wajib menyertakan sitasi ID sumber dalam format [doc_id]. "
    "Jika data belum mencukupi untuk menjawab, nyatakan secara objektif tanpa mengarang angka. "
    "Gunakan bahasa Indonesia yang ringkas, analitis, dan terstruktur (maksimal 2 paragraf atau 4 poin)."
)


def _clean_env(val: str) -> str:
    return val.strip().strip('"').strip("'").strip()


def _is_policy_doc(doc_id: str, source_type: str) -> bool:
    did = doc_id.lower()
    stype = source_type.upper()
    return (
        did.startswith("policy_")
        or any(tag in stype for tag in ("POL", "GUIDE", "RULE", "LABEL"))
    )


def _normalize_and_filter_chunks(raw_hits: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    cleaned: List[Dict[str, Any]] = []
    seen_prefixes = set()

    for h in raw_hits:
        doc_id = str(h.get("doc_id", "unknown"))
        source_type = str(h.get("source_type", "news"))
        if _is_policy_doc(doc_id, source_type):
            continue

        text = str(
            h.get("chunk_text")
            or h.get("content_text")
            or h.get("content")
            or h.get("text")
            or h.get("chunk")
            or ""
        ).strip()
        if not text:
            continue

        prefix_key = re.sub(r"\s+", " ", text[:95]).lower()
        if prefix_key in seen_prefixes:
            continue
        seen_prefixes.add(prefix_key)

        score = float(h.get("final_score") or h.get("rrf_score") or h.get("score") or 0.0)
        cleaned.append({
            "doc_id": doc_id,
            "source_type": source_type,
            "topic_name": str(h.get("topic_name", "UMUM")),
            "snippet": text[:360] + ("..." if len(text) > 360 else ""),
            "full_text": text,
            "score": round(score, 4),
        })
        if len(cleaned) >= limit:
            break

    return cleaned


def _fetch_market_dw_context(retriever: Any) -> Optional[Dict[str, Any]]:
    conn = getattr(retriever, "conn", None)
    if conn is None:
        return None
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT full_date, weighted_sentiment_index, ihsg_close_price,
                       ihsg_daily_return_pct, usd_idr_rate, anomaly_flag
                FROM mart_market_sentiment_correlation
                ORDER BY date_key DESC
                LIMIT 6
                """
            )
            rows = cur.fetchall()
        if not rows:
            return None

        latest = rows[0]
        oldest = rows[-1]
        ihsg_now = float(latest[2])
        ihsg_prev = float(oldest[2])
        pct_change = ((ihsg_now - ihsg_prev) / ihsg_prev * 100.0) if ihsg_prev else 0.0
        trend_label = "menguat (positif)" if pct_change >= 0 else "melemah (terkoreksi)"

        summary_text = (
            f"Data Gold DW (mart_market_sentiment_correlation) per {latest[0]}: "
            f"IHSG ditutup di level {ihsg_now:,.2f} (perubahan {pct_change:+.2f}% dari {oldest[0]} "
            f"di level {ihsg_prev:,.2f}, tren {trend_label}), kurs USD/IDR Rp {float(latest[4]):,.2f}, "
            f"Weighted Sentiment Index {float(latest[1]):+.4f}, status pasar {latest[5]}."
        )
        return {
            "doc_id": "dw_mart_market_latest",
            "source_type": "gold_dw_mart",
            "topic_name": "PASAR_MODAL",
            "snippet": summary_text,
            "full_text": summary_text,
            "score": 1.0,
        }
    except Exception:
        return None


def _call_gemini_api(question: str, context_block: str, api_key: str, primary_model: str) -> tuple[str, str]:
    clean_primary = primary_model.removeprefix("models/")
    candidates: List[str] = []
    for m in [
        clean_primary,
        "gemini-3.6-flash",
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.7-flash",
        "gemini-3.8-flash",
    ]:
        if m and m not in candidates:
            candidates.append(m)

    last_exc: Optional[Exception] = None
    with httpx.Client(timeout=10.0) as client:
        for model_name in candidates:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
            prompt_text = (
                f"{SYSTEM_PROMPT_ID}\n\n"
                f"KONTEKS DATA & DOKUMEN:\n{context_block}\n\n"
                f"PERTANYAAN PENGGUNA:\n{question}"
            )
            payload = {
                "contents": [{"role": "user", "parts": [{"text": prompt_text}]}],
                "generationConfig": {
                    "temperature": 0.2,
                    "maxOutputTokens": 700,
                    "thinkingConfig": {"thinkingBudget": 0},
                },
            }
            try:
                resp = client.post(url, json=payload)
                resp.raise_for_status()
                data = resp.json()
                parts = data["candidates"][0]["content"].get("parts", [])
                text = "".join(
                    p.get("text", "") for p in parts if p.get("text") and not p.get("thought")
                ).strip()
                if text:
                    return text, model_name
            except httpx.TimeoutException as exc:
                last_exc = exc
                continue
            except httpx.HTTPStatusError as exc:
                last_exc = exc
                if exc.response.status_code in {400, 404, 429, 500, 503}:
                    continue
                raise

    if last_exc:
        raise last_exc
    raise RuntimeError("Semua kandidat model Gemini sedang tidak tersedia.")


def _call_groq_api(question: str, context_block: str, api_key: str, model: str) -> str:
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "temperature": 0.2,
        "max_tokens": 700,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_ID},
            {"role": "user", "content": f"KONTEKS DATA & DOKUMEN:\n{context_block}\n\nPERTANYAAN:\n{question}"},
        ],
    }
    with httpx.Client(timeout=12.0) as client:
        resp = client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()


def _build_extractive_answer(chunks: List[Dict[str, Any]]) -> str:
    if not chunks:
        return "Tidak ditemukan dokumen berita atau rilis regulator yang relevan di korpus untuk menjawab pertanyaan tersebut."

    selected = chunks[:4]
    bullets = []
    for c in selected:
        clean_sent = re.sub(r"\s+", " ", c["full_text"]).strip()
        if len(clean_sent) > 250:
            clean_sent = clean_sent[:247].rsplit(" ", 1)[0] + "..."
        bullets.append(f"- {clean_sent} [{c['doc_id']}]")

    return f"Ringkasan berbasis {len(selected)} sumber data & dokumen makroekonomi teratas:\n" + "\n".join(bullets)


def synthesize_rag_answer(
    question: str,
    retriever: Any,
    top_k: int = 5,
    force_extractive: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()

    bundle = retriever.retrieve_grounded_bundle(question)
    guard_check = analyze_with_evidence_rag(question, bundle)

    if guard_check.get("verdict") == "ABSTAIN":
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "question": question,
            "verdict": "ABSTAIN",
            "mode": "abstain_gate",
            "answer": (
                "Pertanyaan berada di luar domain makroekonomi, moneter, fiskal, atau pasar keuangan Indonesia. "
                "Sistem menolak menjawab untuk menjaga akurasi domain."
            ),
            "citations": [],
            "fallback_reason": guard_check.get("abstain_reason"),
            "latency_ms": elapsed_ms,
        }

    raw_hits = retriever.retrieve(
        question,
        top_k_final=max(top_k * 4, 20),
        use_dense=True,
        use_lexical=True,
        use_reranker=True,
    )
    chunks = _normalize_and_filter_chunks(raw_hits, limit=top_k)

    q_low = question.lower()
    if any(k in q_low for k in ("ihsg", "pasar", "saham", "kurs", "rupiah", "sentimen", "indeks")):
        dw_ctx = _fetch_market_dw_context(retriever)
        if dw_ctx:
            chunks = [dw_ctx] + chunks[: max(1, top_k - 1)]

    context_block = "\n".join(
        f"[{c['doc_id']}] ({c['source_type']} | {c['topic_name']}): {c['full_text']}"
        for c in chunks
    )

    provider = _clean_env(os.getenv("LLM_PROVIDER", "gemini")).lower()
    api_key = _clean_env(os.getenv("LLM_API_KEY", ""))
    model = _clean_env(
        os.getenv(
            "LLM_MODEL",
            "gemini-3.6-flash" if provider == "gemini" else "llama-3.1-8b-instant",
        )
    )

    mode = "extractive_fallback"
    fallback_reason = None
    answer_text = ""

    if not force_extractive and api_key and provider in {"gemini", "groq"}:
        try:
            if provider == "gemini":
                answer_text, used_model = _call_gemini_api(question, context_block, api_key, model)
                mode = f"llm_api_gemini ({used_model})"
            else:
                answer_text = _call_groq_api(question, context_block, api_key, model)
                mode = f"llm_api_groq ({model})"
        except Exception as exc:
            detail = ""
            if hasattr(exc, "response"):
                try:
                    msg = exc.response.json().get("error", {}).get("message", "")
                    detail = f" HTTP {exc.response.status_code}: {msg}"
                except Exception:
                    detail = f" HTTP {exc.response.status_code}"
            fallback_reason = f"LLM API unavailable ({type(exc).__name__}{detail}); beralih ke mode ekstraktif."
            answer_text = _build_extractive_answer(chunks)
            mode = "extractive_fallback"
    else:
        if not api_key and not force_extractive:
            fallback_reason = "LLM_API_KEY belum diisi; berjalan dalam mode ekstraktif CPU."
        answer_text = _build_extractive_answer(chunks)

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    public_citations = [
        {
            "doc_id": c["doc_id"],
            "source_type": c["source_type"],
            "topic_name": c["topic_name"],
            "snippet": c["snippet"],
            "score": c["score"],
        }
        for c in chunks
    ]

    return {
        "question": question,
        "verdict": "ANSWERED",
        "mode": mode,
        "answer": answer_text,
        "citations": public_citations,
        "fallback_reason": fallback_reason,
        "latency_ms": elapsed_ms,
    }
