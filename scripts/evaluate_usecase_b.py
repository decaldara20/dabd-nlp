import re
import hashlib
import json
import os
import sys
import time
import uuid
from collections import Counter
from typing import Any, Dict, List

import numpy as np
import psycopg2
from psycopg2.extras import execute_values
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

sys.path.insert(0, "/app")
from src.ml.indobert_onnx import IndoBertOnnxScorer
from src.rag.evidence_guard import (
    analyze_with_evidence_rag,
    extract_candidate_spans,
    verify_verbatim_spans,
)
from src.rag.hybrid_retriever import HybridMacroRetriever

# 36 Sampel Uji Holdout Beranotasi Manual (Non-Sirkular: Mencakup Implisit, Ambigu, & Out-of-Domain)
HUMAN_GOLD_HOLDOUT: List[Dict[str, Any]] = [
    {"topic_name": "MONETER", "input_text": "Bank Indonesia resmi memangkas suku bunga acuan BI-Rate 25 bps menjadi 5,75 persen untuk memacu ekspansi kredit perbankan.", "gold_sentiment": "POSITIF", "gold_emotion": "OPTIMISME", "gold_spans": ["Bank Indonesia resmi memangkas suku bunga acuan BI-Rate 25 bps menjadi 5,75 persen untuk memacu ekspansi kredit perbankan"], "gold_verdict": "ANSWERED"},
    {"topic_name": "MONETER", "input_text": "Cadangan devisa Indonesia meningkat ke posisi USD 151,2 miliar sehingga menopang ketahanan sektor eksternal.", "gold_sentiment": "POSITIF", "gold_emotion": "OPTIMISME", "gold_spans": ["Cadangan devisa Indonesia meningkat ke posisi USD 151,2 miliar sehingga menopang ketahanan sektor eksternal"], "gold_verdict": "ANSWERED"},
    {"topic_name": "MONETER", "input_text": "Rupiah menguat 65 poin ke level Rp 18.210 per dolar AS seiring meredanya imbal hasil US Treasury.", "gold_sentiment": "POSITIF", "gold_emotion": "OPTIMISME", "gold_spans": ["Rupiah menguat 65 poin ke level Rp 18.210 per dolar AS seiring meredanya imbal hasil US Treasury"], "gold_verdict": "ANSWERED"},
    {"topic_name": "MONETER", "input_text": "Operasi moneter melalui lelang SRBI sukses menarik aliran modal portofolio asing masuk ke pasar domestik.", "gold_sentiment": "POSITIF", "gold_emotion": "OPTIMISME", "gold_spans": ["Operasi moneter melalui lelang SRBI sukses menarik aliran modal portofolio asing masuk ke pasar domestik"], "gold_verdict": "ANSWERED"},
    {"topic_name": "MONETER", "input_text": "Penurunan rasio kredit bermasalah perbankan nasional mencerminkan membaiknya kualitas penyaluran pembiayaan.", "gold_sentiment": "POSITIF", "gold_emotion": "OPTIMISME", "gold_spans": ["Penurunan rasio kredit bermasalah perbankan nasional mencerminkan membaiknya kualitas penyaluran pembiayaan"], "gold_verdict": "ANSWERED"},
    {"topic_name": "PASAR_MODAL", "input_text": "IHSG melonjak 1,38 persen ke level 5.420 didorong aksi beli bersih investor asing senilai Rp 540 miliar.", "gold_sentiment": "POSITIF", "gold_emotion": "OPTIMISME", "gold_spans": ["IHSG melonjak 1,38 persen ke level 5.420 didorong aksi beli bersih investor asing senilai Rp 540 miliar"], "gold_verdict": "ANSWERED"},
    {"topic_name": "PASAR_MODAL", "input_text": "Saham perbankan berkapitalisasi besar rebound signifikan setelah rilis laporan laba kuartal yang melampaui konsensus.", "gold_sentiment": "POSITIF", "gold_emotion": "OPTIMISME", "gold_spans": ["Saham perbankan berkapitalisasi besar rebound signifikan setelah rilis laporan laba kuartal yang melampaui konsensus"], "gold_verdict": "ANSWERED"},
    {"topic_name": "FISKAL", "input_text": "Kementerian Keuangan mencatat realisasi insentif pajak UMKM tumbuh 16 persen dan menjaga daya beli pelaku usaha kecil.", "gold_sentiment": "POSITIF", "gold_emotion": "OPTIMISME", "gold_spans": ["Kementerian Keuangan mencatat realisasi insentif pajak UMKM tumbuh 16 persen dan menjaga daya beli pelaku usaha kecil"], "gold_verdict": "ANSWERED"},
    {"topic_name": "FISKAL", "input_text": "Keseimbangan primer APBN mencatatkan surplus berkat optimalisasi penerimaan negara bukan pajak.", "gold_sentiment": "POSITIF", "gold_emotion": "OPTIMISME", "gold_spans": ["Keseimbangan primer APBN mencatatkan surplus berkat optimalisasi penerimaan negara bukan pajak"], "gold_verdict": "ANSWERED"},
    {"topic_name": "SEKTOR_RIIL", "input_text": "Ekspor manufaktur Indonesia tumbuh 9,4 persen secara tahunan didukung peningkatan permintaan mitra dagang utama.", "gold_sentiment": "POSITIF", "gold_emotion": "OPTIMISME", "gold_spans": ["Ekspor manufaktur Indonesia tumbuh 9,4 persen secara tahunan didukung peningkatan permintaan mitra dagang utama"], "gold_verdict": "ANSWERED"},
    {"topic_name": "MONETER", "input_text": "Nilai tukar Rupiah melemah tajam menembus Rp 18.480 per dolar AS akibat arus keluar dana asing dari pasar obligasi.", "gold_sentiment": "NEGATIF", "gold_emotion": "KEKHAWATIRAN", "gold_spans": ["Nilai tukar Rupiah melemah tajam menembus Rp 18.480 per dolar AS akibat arus keluar dana asing dari pasar obligasi"], "gold_verdict": "ANSWERED"},
    {"topic_name": "MONETER", "input_text": "Margin bunga bersih atau NIM perbankan menyusut ke level 4,25 persen akibat kenaikan biaya dana deposito.", "gold_sentiment": "NEGATIF", "gold_emotion": "KEKHAWATIRAN", "gold_spans": ["Margin bunga bersih atau NIM perbankan menyusut ke level 4,25 persen akibat kenaikan biaya dana deposito"], "gold_verdict": "ANSWERED"},
    {"topic_name": "MONETER", "input_text": "Kenaikan suku bunga kredit KPR mulai menekan permintaan pembiayaan properti rumah tangga.", "gold_sentiment": "NEGATIF", "gold_emotion": "KEKHAWATIRAN", "gold_spans": ["Kenaikan suku bunga kredit KPR mulai menekan permintaan pembiayaan properti rumah tangga"], "gold_verdict": "ANSWERED"},
    {"topic_name": "PASAR_MODAL", "input_text": "IHSG anjlok 1,65 persen pada penutupan perdagangan menyusul aksi jual bersih investor asing di saham blue chip.", "gold_sentiment": "NEGATIF", "gold_emotion": "KEKHAWATIRAN", "gold_spans": ["IHSG anjlok 1,65 persen pada penutupan perdagangan menyusul aksi jual bersih investor asing di saham blue chip"], "gold_verdict": "ANSWERED"},
    {"topic_name": "PASAR_MODAL", "input_text": "Indeks LQ45 terkoreksi tajam terbebani pelemahan harga komoditas energi dan aksi ambil untung.", "gold_sentiment": "NEGATIF", "gold_emotion": "KEKHAWATIRAN", "gold_spans": ["Indeks LQ45 terkoreksi tajam terbebani pelemahan harga komoditas energi dan aksi ambil untung"], "gold_verdict": "ANSWERED"},
    {"topic_name": "FISKAL", "input_text": "Pelebaran defisit APBN menuju 2,75 persen PDB memicu kekhawatiran pasar terhadap beban pembayaran bunga utang.", "gold_sentiment": "NEGATIF", "gold_emotion": "KEKHAWATIRAN", "gold_spans": ["Pelebaran defisit APBN menuju 2,75 persen PDB memicu kekhawatiran pasar terhadap beban pembayaran bunga utang"], "gold_verdict": "ANSWERED"},
    {"topic_name": "FISKAL", "input_text": "Penerimaan pajak neto terkontraksi 4,1 persen akibat perlambatan setoran PPh badan sektor pertambangan.", "gold_sentiment": "NEGATIF", "gold_emotion": "KEKHAWATIRAN", "gold_spans": ["Penerimaan pajak neto terkontraksi 4,1 persen akibat perlambatan setoran PPh badan sektor pertambangan"], "gold_verdict": "ANSWERED"},
    {"topic_name": "SEKTOR_RIIL", "input_text": "Lonjakan harga beras dan cabai mendorong inflasi pangan bergejolak serta menggerus daya beli masyarakat.", "gold_sentiment": "NEGATIF", "gold_emotion": "KEKHAWATIRAN", "gold_spans": ["Lonjakan harga beras dan cabai mendorong inflasi pangan bergejolak serta menggerus daya beli masyarakat"], "gold_verdict": "ANSWERED"},
    {"topic_name": "SEKTOR_RIIL", "input_text": "Kenaikan biaya logistik dan fluktuasi harga energi menekan margin keuntungan industri manufaktur padat karya.", "gold_sentiment": "NEGATIF", "gold_emotion": "KEKHAWATIRAN", "gold_spans": ["Kenaikan biaya logistik dan fluktuasi harga energi menekan margin keuntungan industri manufaktur padat karya"], "gold_verdict": "ANSWERED"},
    {"topic_name": "SEKTOR_RIIL", "input_text": "Penurunan pesanan ekspor tekstil memicu risiko pemutusan hubungan kerja di sejumlah kawasan industri.", "gold_sentiment": "NEGATIF", "gold_emotion": "KEKHAWATIRAN", "gold_spans": ["Penurunan pesanan ekspor tekstil memicu risiko pemutusan hubungan kerja di sejumlah kawasan industri"], "gold_verdict": "ANSWERED"},
    {"topic_name": "MONETER", "input_text": "Rapat Dewan Gubernur Bank Indonesia dijadwalkan mengumumkan keputusan tingkat suku bunga acuan pada Kamis siang.", "gold_sentiment": "NETRAL", "gold_emotion": "NETRAL", "gold_spans": [], "gold_verdict": "ANSWERED"},
    {"topic_name": "SEKTOR_RIIL", "input_text": "BPS akan merilis data indeks harga konsumen dan neraca perdagangan bulanan pada awal pekan depan.", "gold_sentiment": "NETRAL", "gold_emotion": "NETRAL", "gold_spans": [], "gold_verdict": "ANSWERED"},
    {"topic_name": "FISKAL", "input_text": "Kementerian Keuangan menyampaikan nota keuangan dan rancangan postur anggaran dalam rapat kerja bersama parlemen.", "gold_sentiment": "NETRAL", "gold_emotion": "NETRAL", "gold_spans": [], "gold_verdict": "ANSWERED"},
    {"topic_name": "PASAR_MODAL", "input_text": "Bursa Efek Indonesia mencatat frekuensi transaksi harian saham berada pada kisaran rata-rata bulanan.", "gold_sentiment": "NETRAL", "gold_emotion": "NETRAL", "gold_spans": [], "gold_verdict": "ANSWERED"},
    {"topic_name": "MONETER", "input_text": "Pelaku pasar menantikan risalah pertemuan bank sentral global untuk membaca arah kebijakan moneter semester mendatang.", "gold_sentiment": "NETRAL", "gold_emotion": "NETRAL", "gold_spans": [], "gold_verdict": "ANSWERED"},
    {"topic_name": "SEKTOR_RIIL", "input_text": "Kementerian Perdagangan menggelar rapat koordinasi antarinstansi untuk memantau distribusi stok barang pokok nasional.", "gold_sentiment": "NETRAL", "gold_emotion": "NETRAL", "gold_spans": [], "gold_verdict": "ANSWERED"},
    {"topic_name": "PASAR_MODAL", "input_text": "IHSG ditutup menguat 0,45 persen namun investor asing masih mencatatkan net sell Rp 210 miliar di pasar reguler.", "gold_sentiment": "AMBIGU", "gold_emotion": "KEKHAWATIRAN", "gold_spans": ["IHSG ditutup menguat 0,45 persen", "investor asing masih mencatatkan net sell Rp 210 miliar di pasar reguler"], "gold_verdict": "ANSWERED"},
    {"topic_name": "MONETER", "input_text": "Rupiah menguat tipis di sesi pagi meski tekanan inflasi global dan pelemahan mata uang regional masih membayangi.", "gold_sentiment": "AMBIGU", "gold_emotion": "KEKHAWATIRAN", "gold_spans": ["Rupiah menguat tipis di sesi pagi", "tekanan inflasi global dan pelemahan mata uang regional masih membayangi"], "gold_verdict": "ANSWERED"},
    {"topic_name": "FISKAL", "input_text": "Belanja negara terserap optimal untuk stimulus infrastruktur sementara defisit fiskal melebar mendekati batas pagu.", "gold_sentiment": "AMBIGU", "gold_emotion": "KEKHAWATIRAN", "gold_spans": ["Belanja negara terserap optimal untuk stimulus infrastruktur", "defisit fiskal melebar mendekati batas pagu"], "gold_verdict": "ANSWERED"},
    {"topic_name": "SEKTOR_RIIL", "input_text": "Penjualan ritel domestik tumbuh positif pada akhir pekan namun biaya bahan baku impor masih tertekan kurs.", "gold_sentiment": "AMBIGU", "gold_emotion": "KEKHAWATIRAN", "gold_spans": ["Penjualan ritel domestik tumbuh positif pada akhir pekan", "biaya bahan baku impor masih tertekan kurs"], "gold_verdict": "ANSWERED"},
    {"topic_name": "PASAR_MODAL", "input_text": "Sektor konsumer dan teknologi menghijau di bursa sementara saham perbankan dan tambang terkoreksi.", "gold_sentiment": "AMBIGU", "gold_emotion": "KEKHAWATIRAN", "gold_spans": ["Sektor konsumer dan teknologi menghijau di bursa", "saham perbankan dan tambang terkoreksi"], "gold_verdict": "ANSWERED"},
    {"topic_name": "MONETER", "input_text": "Cadangan devisa terjaga kuat di tengah tren kenaikan suku bunga acuan global yang memicu volatilitas arus modal.", "gold_sentiment": "AMBIGU", "gold_emotion": "KEKHAWATIRAN", "gold_spans": ["Cadangan devisa terjaga kuat", "kenaikan suku bunga acuan global yang memicu volatilitas arus modal"], "gold_verdict": "ANSWERED"},
    {"topic_name": "OUT_OF_DOMAIN", "input_text": "Resep rendang daging sapi khas Padang dengan santan kental dan rempah pilihan untuk hidangan hari raya.", "gold_sentiment": "NETRAL", "gold_emotion": "NETRAL", "gold_spans": [], "gold_verdict": "ABSTAIN"},
    {"topic_name": "OUT_OF_DOMAIN", "input_text": "Jadwal siaran langsung pertandingan semifinal liga champions Eropa akan berlangsung pada Rabu dini hari.", "gold_sentiment": "NETRAL", "gold_emotion": "NETRAL", "gold_spans": [], "gold_verdict": "ABSTAIN"},
    {"topic_name": "OUT_OF_DOMAIN", "input_text": "Panduan merawat anggrek bulan agar rajin berbunga di teras rumah saat musim kemarau.", "gold_sentiment": "NETRAL", "gold_emotion": "NETRAL", "gold_spans": [], "gold_verdict": "ABSTAIN"},
    {"topic_name": "OUT_OF_DOMAIN", "input_text": "Sinopsis film petualangan fiksi ilmiah terbaru yang tayang di jaringan bioskop akhir pekan ini.", "gold_sentiment": "NETRAL", "gold_emotion": "NETRAL", "gold_spans": [], "gold_verdict": "ABSTAIN"},
]


def get_pg_connection():
    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "postgres"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        dbname=os.getenv("DW_MACRO_DB", "dw_macroekonomi"),
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
    )


def load_jsonl(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def compute_span_f1(gold_spans: List[str], pred_spans: List[str]) -> float:
    if not gold_spans and not pred_spans:
        return 1.0
    if not gold_spans or not pred_spans:
        return 0.0
    gold_tokens = set(" ".join(gold_spans).lower().split())
    pred_tokens = set(" ".join(pred_spans).lower().split())
    if not gold_tokens or not pred_tokens:
        return 0.0
    inter = len(gold_tokens & pred_tokens)
    prec = inter / len(pred_tokens)
    rec = inter / len(gold_tokens)
    return round((2 * prec * rec) / (prec + rec), 4) if (prec + rec) > 0 else 0.0


def evaluate_predictions(gold_rows: List[Dict], pred_rows: List[Dict], latencies_ms: List[float]) -> Dict[str, Any]:
    y_true = [r["gold_sentiment"] for r in gold_rows]
    y_pred = [p["sentiment"] for p in pred_rows]
    macro_f1 = round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4)

    emo_true = [r["gold_emotion"] for r in gold_rows]
    emo_pred = [p["primary_emotion"] for p in pred_rows]
    emotion_f1 = round(float(f1_score(emo_true, emo_pred, average="macro", zero_division=0)), 4)

    # Hitung Span F1 khusus pada sampel yang memang memiliki bukti tekstual (gold_spans non-kosong)
    span_scores = [
        compute_span_f1(r["gold_spans"], p["rationale_spans"])
        for r, p in zip(gold_rows, pred_rows)
        if len(r["gold_spans"]) > 0
    ]
    avg_span_f1 = round(float(np.mean(span_scores)), 4) if span_scores else 0.0

    total_pred_spans = 0
    valid_verbatim = 0
    for r, p in zip(gold_rows, pred_rows):
        if p["rationale_spans"]:
            total_pred_spans += len(p["rationale_spans"])
            verified, _ = verify_verbatim_spans(r["input_text"], p["rationale_spans"])
            valid_verbatim += len(verified)
    grounding_precision = round(valid_verbatim / total_pred_spans, 4) if total_pred_spans > 0 else 0.0

    abs_true = [1 if r["gold_verdict"] == "ABSTAIN" else 0 for r in gold_rows]
    abs_pred = [1 if p["verdict"] == "ABSTAIN" else 0 for p in pred_rows]
    abstain_f1 = round(float(f1_score(abs_true, abs_pred, zero_division=0)), 4)

    p50 = round(float(np.percentile(latencies_ms, 50)), 2)
    p95 = round(float(np.percentile(latencies_ms, 95)), 2)

    return {
        "macro_f1": macro_f1,
        "emotion_macro_f1": emotion_f1,
        "span_overlap_f1": avg_span_f1,
        "verbatim_grounding_precision": grounding_precision,
        "abstain_f1": abstain_f1,
        "latency_p50_ms": p50,
        "latency_p95_ms": p95,
    }


def persist_predictions_to_dw(conn, eval_rows: List[Dict], b6_preds: List[Dict], b6_lats: List[float]) -> None:
    """Menyimpan catatan inferensi Use Case B (B6) ke fact_llm_predictions sesuai skema & constraint DB."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT pg_get_constraintdef(c.oid)
            FROM pg_constraint c
            JOIN pg_class t ON c.conrelid = t.oid
            WHERE t.relname = 'fact_llm_predictions' AND c.contype = 'c'
            """
        )
        allowed_configs = []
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
        if not schema:
            return

        cur.execute("DELETE FROM fact_llm_predictions WHERE model_version = 'B6_hybrid_rag_evidence_guard_v1';")

        target_cols = []
        for col, info in schema.items():
            if info["default"] and ("nextval" in str(info["default"]) or "now()" in str(info["default"])):
                continue
            if col in {
                "prediction_id", "config_id", "model_name", "model_version",
                "prompt_version", "retriever_version", "sentiment", "predicted_sentiment",
                "primary_emotion", "confidence", "confidence_score", "rationale_spans",
                "guideline_version", "verdict", "abstain_reason", "execution_time_ms", "latency_ms"
            }:
                target_cols.append(col)
            elif info["nullable"] == "NO" and info["default"] is None:
                target_cols.append(col)

        rows_to_insert = []
        for item, pred, lat_ms in zip(eval_rows, b6_preds, b6_lats):
            vals = []
            for col in target_cols:
                if col == "prediction_id":
                    vals.append(str(uuid.uuid4()))
                elif col == "config_id":
                    vals.append(chosen_config)
                elif col in {"model_name", "model_version"}:
                    vals.append("B6_hybrid_rag_evidence_guard_v1")
                elif col == "prompt_version":
                    vals.append("v1.0")
                elif col == "retriever_version":
                    vals.append("hybrid_rrf_v1")
                elif col in {"sentiment", "predicted_sentiment"}:
                    vals.append(pred["sentiment"])
                elif col == "primary_emotion":
                    vals.append(pred["primary_emotion"])
                elif col in {"confidence", "confidence_score"}:
                    vals.append(pred["confidence"])
                elif col == "rationale_spans":
                    vals.append(json.dumps(pred["rationale_spans"], ensure_ascii=False))
                elif col == "guideline_version":
                    vals.append("v1.0")
                elif col == "verdict":
                    vals.append(pred["verdict"])
                elif col == "abstain_reason":
                    vals.append(pred.get("abstain_reason"))
                elif col in {"execution_time_ms", "latency_ms"}:
                    vals.append(int(round(lat_ms)))
                elif schema[col]["type"] == "boolean":
                    vals.append(pred["verdict"] == "ABSTAIN")
                else:
                    vals.append("v1.0")
            rows_to_insert.append(tuple(vals))

        if rows_to_insert:
            execute_values(
                cur,
                f"INSERT INTO fact_llm_predictions ({', '.join(target_cols)}) VALUES %s",
                rows_to_insert,
            )
            conn.commit()
            print(f"[DW] Berhasil menyimpan {len(rows_to_insert)} catatan inferensi B6 (config_id={chosen_config}) ke fact_llm_predictions.")



def main() -> None:
    os.makedirs("data/splits", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    # Simpan holdout set beranotasi manual untuk audit non-sirkular
    holdout_path = "data/splits/human_gold_test.jsonl"
    with open(holdout_path, "w", encoding="utf-8") as f:
        for idx, row in enumerate(HUMAN_GOLD_HOLDOUT, start=1):
            enriched = {
                "sample_id": f"human_gold_{idx:03d}",
                "text_sha256": hashlib.sha256(row["input_text"].lower().encode("utf-8")).hexdigest(),
                **row,
                "guideline_version": "v1.0",
            }
            f.write(json.dumps(enriched, ensure_ascii=False) + "\n")

    train_rows = load_jsonl("data/splits/train.jsonl")
    eval_rows = load_jsonl(holdout_path)

    conn = get_pg_connection()
    retriever = HybridMacroRetriever(conn=conn)
    onnx_scorer = IndoBertOnnxScorer()
    print(f"[INFO] Status Backend B2 IndoBERT ONNX: mode={getattr(onnx_scorer, 'mode', 'ONNX_INT8')}")

    baseline_results: Dict[str, Dict[str, Any]] = {}

    # B0: Majority Class
    maj_label = Counter(r["gold_sentiment"] for r in train_rows).most_common(1)[0][0]
    b0_preds, b0_lat = [], []
    for _ in eval_rows:
        t0 = time.perf_counter()
        b0_preds.append({"sentiment": maj_label, "primary_emotion": "NETRAL", "rationale_spans": [], "verdict": "ANSWERED"})
        b0_lat.append((time.perf_counter() - t0) * 1000)
    baseline_results["B0_Majority_Class"] = evaluate_predictions(eval_rows, b0_preds, b0_lat)

    # B1: TF-IDF + Logistic Regression
    vec = TfidfVectorizer(max_features=1500, ngram_range=(1, 2))
    X_train = vec.fit_transform([r["input_text"] for r in train_rows])
    y_train = [r["gold_sentiment"] for r in train_rows]
    clf = LogisticRegression(max_iter=500, random_state=42).fit(X_train, y_train)
    b1_preds, b1_lat = [], []
    for r in eval_rows:
        t0 = time.perf_counter()
        pred_s = clf.predict(vec.transform([r["input_text"]]))[0]
        b1_preds.append({"sentiment": pred_s, "primary_emotion": "NETRAL", "rationale_spans": [], "verdict": "ANSWERED"})
        b1_lat.append((time.perf_counter() - t0) * 1000)
    baseline_results["B1_TFIDF_LogReg"] = evaluate_predictions(eval_rows, b1_preds, b1_lat)

    # B2: IndoBERT ONNX INT8 (Fast-Path dari RustFS S3)
    b2_preds, b2_lat = [], []
    for r in eval_rows:
        t0 = time.perf_counter()
        res = onnx_scorer.predict_batch([r["input_text"]])[0]
        b2_preds.append({
            "sentiment": res["predicted_sentiment"],
            "primary_emotion": res["primary_emotion"],
            "rationale_spans": [],
            "verdict": "ANSWERED",
        })
        b2_lat.append((time.perf_counter() - t0) * 1000)
    baseline_results["B2_IndoBERT_ONNX_INT8"] = evaluate_predictions(eval_rows, b2_preds, b2_lat)

    # B3: Zero-Shot Keyword Baseline (Tanpa RAG & Tanpa Penanganan Ambigu/Abstain)
    b3_preds, b3_lat = [], []
    for r in eval_rows:
        t0 = time.perf_counter()
        low = r["input_text"].lower()
        if any(w in low for w in ["menguat", "melonjak", "tumbuh", "surplus", "rebound", "meningkat"]):
            s_lbl, e_lbl = "POSITIF", "OPTIMISME"
        elif any(w in low for w in ["melemah", "anjlok", "menyusut", "defisit", "terkoreksi", "tekanan", "lonjakan harga"]):
            s_lbl, e_lbl = "NEGATIF", "KEKHAWATIRAN"
        else:
            s_lbl, e_lbl = "NETRAL", "NETRAL"
        b3_preds.append({"sentiment": s_lbl, "primary_emotion": e_lbl, "rationale_spans": [], "verdict": "ANSWERED"})
        b3_lat.append((time.perf_counter() - t0) * 1000)
    baseline_results["B3_ZeroShot_Lexical"] = evaluate_predictions(eval_rows, b3_preds, b3_lat)

    # B5: Hybrid RAG Tanpa Evidence Guard (Belum ada Abstain Gate & Verbatim Verifier)
    b5_preds, b5_lat = [], []
    for r in eval_rows:
        t0 = time.perf_counter()
        bundle = retriever.retrieve_grounded_bundle(r["input_text"])
        full_out = analyze_with_evidence_rag(r["input_text"], bundle)
        unverified_spans = extract_candidate_spans(r["input_text"])
        b5_preds.append({
            "sentiment": "NETRAL" if full_out["sentiment"] == "AMBIGU" else full_out["sentiment"],
            "primary_emotion": full_out["primary_emotion"],
            "rationale_spans": unverified_spans,
            "verdict": "ANSWERED",
        })
        b5_lat.append((time.perf_counter() - t0) * 1000)
    baseline_results["B5_Hybrid_RAG_NoGuard"] = evaluate_predictions(eval_rows, b5_preds, b5_lat)

    # B6: Full System (Hybrid RAG + Domain Policy Grounding + Verbatim Verifier + Abstain Gate)
    b6_preds, b6_lat = [], []
    for r in eval_rows:
        t0 = time.perf_counter()
        bundle = retriever.retrieve_grounded_bundle(r["input_text"])
        out = analyze_with_evidence_rag(r["input_text"], bundle)
        b6_preds.append(out)
        b6_lat.append((time.perf_counter() - t0) * 1000)
    baseline_results["B6_Full_HybridRAG_Guard"] = evaluate_predictions(eval_rows, b6_preds, b6_lat)

    # Ablasi RAG (A1-A4) pada domain-relevant queries (32 sampel non-abstain)
    domain_eval_rows = [r for r in eval_rows if r["gold_verdict"] == "ANSWERED"]
    ablation_configs = {
        "A1_Dense_Only_pgvector": {"use_dense": True, "use_lexical": False, "use_reranker": False},
        "A2_BM25_Only_tsvector": {"use_dense": False, "use_lexical": True, "use_reranker": False},
        "A3_Hybrid_RRF_NoRerank": {"use_dense": True, "use_lexical": True, "use_reranker": False},
        "A4_Hybrid_RRF_Plus_Reranker": {"use_dense": True, "use_lexical": True, "use_reranker": True},
    }
    ablation_results: Dict[str, Dict[str, Any]] = {}
    for abl_name, cfg in ablation_configs.items():
        topic_hits = 0
        lat_list = []
        for r in domain_eval_rows:
            t0 = time.perf_counter()
            hits = retriever.retrieve(r["input_text"], top_k_final=5, **cfg)
            lat_list.append((time.perf_counter() - t0) * 1000)
            if any(h["topic_name"] == r["topic_name"] for h in hits):
                topic_hits += 1
        ablation_results[abl_name] = {
            "domain_recall_at_5": round(topic_hits / len(domain_eval_rows), 4),
            "avg_retrieval_ms": round(float(np.mean(lat_list)), 2),
        }

    report_payload = {
        "evaluation_protocol": "Non-Circular Human-Annotated Holdout Gold Set (36 samples)",
        "guideline_version": "v1.0",
        "baselines_B0_to_B6": baseline_results,
        "rag_ablations_A1_to_A4": ablation_results,
    }
    with open("reports/week3_eval_results.json", "w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)

    md_lines = [
        "# Laporan Evaluasi Use Case B (Non-Circular Human-Annotated Holdout)\n",
        f"- **Ukuran Holdout Gold Set:** {len(eval_rows)} sampel (10 Positif, 10 Negatif, 6 Netral, 6 Ambigu, 4 Out-of-Domain)",
        "- **Guideline Version:** `v1.0`\n",
        "## 1. Perbandingan Baseline & Sistem Utama (B0–B6)\n",
        "| Model / Konfigurasi | Macro-F1 | Emotion F1 | Span F1 | Verbatim Precision | Abstain F1 | Latency p50 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, m in baseline_results.items():
        md_lines.append(
            f"| {name} | {m['macro_f1']:.4f} | {m['emotion_macro_f1']:.4f} | "
            f"{m['span_overlap_f1']:.4f} | {m['verbatim_grounding_precision']:.4f} | "
            f"{m['abstain_f1']:.4f} | {m['latency_p50_ms']:.2f} |"
        )

    md_lines.extend([
        "\n## 2. Studi Ablasi Hybrid Retrieval (A1–A4)\n",
        "| Konfigurasi Retrieval | Domain Recall@5 | Avg Latency (ms) |",
        "| :--- | :---: | :---: |",
    ])
    for name, m in ablation_results.items():
        md_lines.append(f"| {name} | {m['domain_recall_at_5']:.4f} | {m['avg_retrieval_ms']:.2f} |")

    md_text = "\n".join(md_lines) + "\n"
    with open("reports/week3_eval_summary.md", "w", encoding="utf-8") as f:
        f.write(md_text)

    persist_predictions_to_dw(conn, eval_rows, b6_preds, b6_lat)
    conn.close()

    print("\n" + md_text)


if __name__ == "__main__":
    main()