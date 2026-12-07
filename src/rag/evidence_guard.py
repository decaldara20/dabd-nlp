import re
from typing import Any, Dict, List, Tuple

MACRO_DOMAIN_KEYWORDS = {
    "ihsg", "saham", "bursa", "lq45", "idx", "bei", "obligasi", "rupiah", "kurs", "dolar",
    "bi-rate", "bi rate", "suku bunga", "bank indonesia", "inflasi", "ihk", "bps",
    "apbn", "pajak", "ppn", "fiskal", "kemenkeu", "subsidi", "defisit", "ekonomi",
    "pdb", "ekspor", "impor", "umkm", "kredit", "kpr", "nim", "perbankan", "moneter",
    "srbi", "the fed", "investasi", "investor", "asing", "net buy", "net sell", "pangan",
}

POS_PATTERNS = [
    r"\bmenguat\b", r"\bmenanjak\b", r"\bhijau\b", r"\brebound\b", r"\bsurplus\b",
    r"\btumbuh\b", r"\bnet buy\b", r"\bborong\b", r"\binsentif\b", r"\bterjaga\b",
    r"\bstabil\b", r"\bjuara\b", r"\bpositif\b", r"\b(ihsg|ekonomi|laba|ekspor)\s+naik\b",
]

NEG_PATTERNS = [
    r"\bmelemah\b", r"\banjlok\b", r"\btertekan\b", r"\bmenyusut\b", r"\bdefisit\b",
    r"\bturun\b", r"\bkoreksi\b", r"\bpelemahan\b", r"\bbeban\b", r"\brisiko\b",
    r"\binflasi\b", r"\bkenaikan\s+(bi-rate|bi rate|suku bunga|harga)\b", r"\bnet sell\b",
]


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def verify_verbatim_spans(source_text: str, candidate_spans: List[str]) -> Tuple[List[str], float]:
    """Memverifikasi bahwa setiap kutipan bukti muncul secara harfiah (exact substring) di teks input."""
    norm_source = _normalize_ws(source_text)
    lower_source = norm_source.lower()

    verified: List[str] = []
    for span in candidate_spans:
        clean_span = _normalize_ws(span)
        if len(clean_span) < 6:
            continue
        idx = lower_source.find(clean_span.lower())
        if idx != -1:
            exact_slice = norm_source[idx : idx + len(clean_span)]
            if exact_slice not in verified:
                verified.append(exact_slice)

    precision_ratio = round(len(verified) / len(candidate_spans), 3) if candidate_spans else 0.0
    return verified, precision_ratio


def extract_candidate_spans(source_text: str) -> List[str]:
    """Mengekstrak klausa bukti finansial harfiah tanpa memotong angka desimal (misal 5.242)."""
    clauses = re.split(
        r"(?<!\d)[.!?]+(?!\d)|[;]+|\b(?:meski|namun|tetapi|sedangkan|sementara)\b",
        source_text,
        flags=re.IGNORECASE,
    )
    selected = []
    for c in clauses:
        clean_c = _normalize_ws(c)
        if len(clean_c) < 12:
            continue
        low = clean_c.lower()
        has_cue = any(re.search(p, low) for p in POS_PATTERNS + NEG_PATTERNS)
        has_num = bool(re.search(r"\d+[,.]?\d*\s*(%|persen|poin|triliun|miliar|bps)", low))
        if has_cue or has_num:
            selected.append(clean_c[:160])
    return selected[:3]


def evaluate_abstain_gate(
    source_text: str,
    max_evidence_similarity: float,
    verified_spans: List[str],
    confidence: float,
) -> Tuple[bool, str]:
    """Gerbang penolakan (Abstain Gate) untuk kueri di luar domain atau bukti tidak memadai."""
    lowered = source_text.lower()
    domain_hits = sum(1 for kw in MACRO_DOMAIN_KEYWORDS if kw in lowered)

    if domain_hits == 0 and max_evidence_similarity < 0.48:
        return True, "OUT_OF_DOMAIN: Teks tidak memuat indikator makroekonomi, fiskal, moneter, atau pasar keuangan."

    if len(verified_spans) == 0 and confidence < 0.55:
        return True, "INSUFFICIENT_VERBATIM_EVIDENCE: Tidak ditemukan rentang bukti tekstual yang terverifikasi."

    return False, ""


def analyze_with_evidence_rag(source_text: str, rag_bundle: Dict[str, Any]) -> Dict[str, Any]:
    """Mesin Inferensi Use Case B berbasis Hybrid RAG + Verbatim Evidence Verifier."""
    max_sim = rag_bundle.get("max_evidence_similarity", 0.0)
    raw_spans = extract_candidate_spans(source_text)
    verified_spans, span_precision = verify_verbatim_spans(source_text, raw_spans)

    lowered = source_text.lower()
    pos_hits = sum(1 for p in POS_PATTERNS if re.search(p, lowered))
    neg_hits = sum(1 for p in NEG_PATTERNS if re.search(p, lowered))
    has_contrast = bool(re.search(r"\b(meski|namun|tetapi|di tengah|sementara)\b", lowered))

    if pos_hits > 0 and neg_hits > 0 and has_contrast:
        sentiment = "AMBIGU"
        emotion = "KEKHAWATIRAN"
        confidence = 0.86
    elif pos_hits > neg_hits:
        sentiment = "POSITIF"
        emotion = "OPTIMISME"
        confidence = min(0.95, 0.74 + (0.06 * pos_hits))
    elif neg_hits > pos_hits:
        sentiment = "NEGATIF"
        emotion = "KEKHAWATIRAN"
        confidence = min(0.95, 0.74 + (0.06 * neg_hits))
    else:
        sentiment = "NETRAL"
        emotion = "NETRAL"
        confidence = 0.76

    should_abstain, abstain_reason = evaluate_abstain_gate(
        source_text=source_text,
        max_evidence_similarity=max_sim,
        verified_spans=verified_spans,
        confidence=confidence,
    )

    if should_abstain:
        return {
            "sentiment": "NETRAL",
            "primary_emotion": "NETRAL",
            "confidence": round(confidence, 3),
            "rationale_spans": [],
            "guideline_version": "v1.0",
            "verdict": "ABSTAIN",
            "abstain_reason": abstain_reason,
            "rag_diagnostics": {
                "max_evidence_similarity": max_sim,
                "span_precision": 0.0,
                "retrieved_policy_count": len(rag_bundle.get("policy_rules", [])),
                "retrieved_evidence_count": len(rag_bundle.get("domain_evidences", [])),
            },
        }

    return {
        "sentiment": sentiment,
        "primary_emotion": emotion,
        "confidence": round(confidence, 3),
        "rationale_spans": verified_spans,
        "guideline_version": "v1.0",
        "verdict": "ANSWERED",
        "abstain_reason": None,
        "rag_diagnostics": {
            "max_evidence_similarity": max_sim,
            "span_precision": span_precision,
            "retrieved_policy_count": len(rag_bundle.get("policy_rules", [])),
            "retrieved_evidence_count": len(rag_bundle.get("domain_evidences", [])),
        },
    }