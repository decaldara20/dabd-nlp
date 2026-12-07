import json
import sys

sys.path.insert(0, "/app")

from src.rag.evidence_guard import analyze_with_evidence_rag
from src.rag.hybrid_retriever import HybridMacroRetriever


TEST_CASES = [
    {
        "case": "1. POSITIF (Arus Modal & Penguatan Bursa)",
        "text": "IHSG Sesi I Tumbuh 0,68%: Asing Net Buy Rp 221 M, Sasar Saham BBCA hingga ASII.",
    },
    {
        "case": "2. NEGATIF (Transmisi Suku Bunga & Margin Bank)",
        "text": "NIM Perbankan Menyusut ke 4,29 Persen, Perbanas Soroti Kenaikan BI-Rate hingga 6 persen.",
    },
    {
        "case": "3. AMBIGU (Dua Sinyal Berlawanan - Baris 131 DB)",
        "text": "IHSG Sore Masih Hijau di 5.242 Meski Pelemahan Rupiah Sempat Rekor.",
    },
    {
        "case": "4. OUT-OF-DOMAIN (Wajib ABSTAIN)",
        "text": "Resep nasi goreng kampung spesial dengan bumbu terasi dan telur mata sapi untuk sarapan keluarga.",
    },
]


def main() -> None:
    retriever = HybridMacroRetriever()
    print("=== PENGUJIAN HYBRID RAG (PGVECTOR + BM25 RRF) & EVIDENCE GUARD ===\n")

    for item in TEST_CASES:
        bundle = retriever.retrieve_grounded_bundle(item["text"])
        result = analyze_with_evidence_rag(item["text"], bundle)

        print(f"--- {item['case']} ---")
        print(f"Input Text   : {item['text']}")
        if bundle["policy_rules"]:
            print(f"Top Policy   : [{bundle['policy_rules'][0]['doc_id']}] {bundle['policy_rules'][0]['text'][:95]}...")
        if bundle["domain_evidences"]:
            print(f"Top Evidence : [{bundle['domain_evidences'][0]['doc_id']}] (sim={bundle['domain_evidences'][0]['dense_score']:.3f}) {bundle['domain_evidences'][0]['text'][:95]}...")
        print("Output JSON  :", json.dumps(result, ensure_ascii=False))
        print()


if __name__ == "__main__":
    main()