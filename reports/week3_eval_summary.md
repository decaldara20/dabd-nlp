# Laporan Evaluasi Use Case B (Non-Circular Human-Annotated Holdout)

- **Ukuran Holdout Gold Set:** 36 sampel (10 Positif, 10 Negatif, 6 Netral, 6 Ambigu, 4 Out-of-Domain)
- **Guideline Version:** `v1.0`

## 1. Perbandingan Baseline & Sistem Utama (B0–B6)

| Model / Konfigurasi | Macro-F1 | Emotion F1 | Span F1 | Verbatim Precision | Abstain F1 | Latency p50 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| B0_Majority_Class | 0.1087 | 0.1449 | 0.0000 | 0.0000 | 0.0000 | 0.00 |
| B1_TFIDF_LogReg | 0.4135 | 0.1449 | 0.0000 | 0.0000 | 0.0000 | 0.94 |
| B2_IndoBERT_ONNX_INT8 | 0.1000 | 0.1000 | 0.0000 | 0.0000 | 0.0000 | 20.57 |
| B3_ZeroShot_Lexical | 0.5202 | 0.6937 | 0.0000 | 0.0000 | 0.0000 | 0.00 |
| B5_Hybrid_RAG_NoGuard | 0.5334 | 0.7592 | 0.8283 | 1.0000 | 0.0000 | 53.61 |
| B6_Full_HybridRAG_Guard | 0.7558 | 0.7592 | 0.8283 | 1.0000 | 0.8889 | 50.77 |

## 2. Studi Ablasi Hybrid Retrieval (A1–A4)

| Konfigurasi Retrieval | Domain Recall@5 | Avg Latency (ms) |
| :--- | :---: | :---: |
| A1_Dense_Only_pgvector | 1.0000 | 22.76 |
| A2_BM25_Only_tsvector | 0.9062 | 2.67 |
| A3_Hybrid_RRF_NoRerank | 0.9688 | 26.43 |
| A4_Hybrid_RRF_Plus_Reranker | 0.9688 | 37.22 |
