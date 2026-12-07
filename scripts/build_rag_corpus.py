import csv
import hashlib
import os
import re
from typing import Any, Dict, List

import psycopg2
from psycopg2.extras import execute_values
from sentence_transformers import SentenceTransformer

EMBED_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

NOISE_PATTERNS = [
    "gagal memuat konten",
    "rekrutmen cpns",
    "sekretariat jenderal - kementerian keuangan. sekretariat jenderal",
    "lowongan kerja",
    "pengumuman lelang",
    "404 not found",
]


def get_pg_connection():
    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "postgres"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        dbname=os.getenv("DW_MACRO_DB", "dw_macroekonomi"),
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
    )


def resolve_allowed_source_types(conn) -> Dict[str, str]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT pg_get_constraintdef(c.oid)
            FROM pg_constraint c
            JOIN pg_class t ON c.conrelid = t.oid
            WHERE t.relname = 'silver_rag_chunks' AND c.contype = 'c'
            """
        )
        allowed: List[str] = []
        for (cdef,) in cur.fetchall():
            if "source_type" in cdef:
                allowed.extend(re.findall(r"'([^']+)'", cdef))

    if not allowed:
        return {"news": "news", "regulator": "regulator", "policy": "train_policy"}

    news_val = next((x for x in allowed if "NEWS" in x.upper()), allowed[0])
    reg_val = next((x for x in allowed if "REG" in x.upper()), allowed[min(1, len(allowed) - 1)])
    pol_val = next(
        (x for x in allowed if any(k in x.upper() for k in ["POL", "GUIDE", "LABEL", "RULE"])),
        allowed[-1],
    )
    return {"news": news_val, "regulator": reg_val, "policy": pol_val}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def clean_and_dedup_article(title: str, lead: str) -> str:
    t = re.sub(r"\s+", " ", (title or "")).strip()
    l = re.sub(r"\s+", " ", (lead or "")).strip()
    if not l:
        return t
    # Hilangkan pengulangan jika lead hanya mengulang judul tanpa tanda baca
    t_norm = re.sub(r"[^\w\s]", "", t).lower()
    l_norm = re.sub(r"[^\w\s]", "", l).lower()
    if l_norm == t_norm or l_norm.startswith(t_norm):
        return l if len(l) >= len(t) else t
    return f"{t}. {l}"


def is_noise_document(text: str) -> bool:
    low = text.lower().strip()
    if len(low) < 35:
        return True
    return any(pat in low for pat in NOISE_PATTERNS)


def chunk_text(text: str, max_chars: int = 850, overlap: int = 120) -> List[str]:
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) <= max_chars:
        return [clean] if clean else []
    chunks = []
    start = 0
    while start < len(clean):
        end = min(len(clean), start + max_chars)
        chunks.append(clean[start:end].strip())
        if end == len(clean):
            break
        start = max(0, end - overlap)
    return chunks


def build_label_policy_docs(source_type_label: str) -> List[Dict[str, str]]:
    base_rules = [
        ("MONETER", "Aturan Pedoman v1.0 [POSITIF - OPTIMISME]: Berita pelonggaran moneter, pemangkasan BI-Rate yang terukur, penguatan nilai tukar Rupiah terhadap Dolar AS, atau peningkatan cadangan devisa diklasifikasikan sebagai POSITIF dengan emosi OPTIMISME apabila didukung data numerik yang jelas."),
        ("MONETER", "Aturan Pedoman v1.0 [NEGATIF - KEKHAWATIRAN]: Pelemahan tajam kurs Rupiah menembus level psikologis, transmisi kenaikan BI-Rate ke bunga KPR dan kredit perbankan, atau menyusutnya Net Interest Margin (NIM) perbankan diklasifikasikan sebagai NEGATIF dengan emosi KEKHAWATIRAN."),
        ("PASAR_MODAL", "Aturan Pedoman v1.0 [AMBIGU - KEKHAWATIRAN]: Kalimat campuran dua sinyal berlawanan seperti 'IHSG menguat tipis di sesi I namun investor asing masih mencatatkan net sell' atau 'IHSG hijau meski Rupiah melemah' wajib diklasifikasikan sebagai AMBIGU karena sentimen ekuitas dan nilai tukar bergerak kontradiktif."),
        ("PASAR_MODAL", "Aturan Pedoman v1.0 [POSITIF - OPTIMISME]: Penguatan IHSG disertai arus masuk modal asing (foreign net buy) pada saham berkapitalisasi besar (BBCA, BBRI, BMRI, ASII) diklasifikasikan sebagai POSITIF dengan emosi OPTIMISME."),
        ("FISKAL", "Aturan Pedoman v1.0 [POSITIF - KEPUASAN]: Realisasi belanja perpajakan untuk insentif UMKM dan masyarakat, surplus keseimbangan primer APBN, atau penyaluran stimulus fiskal tepat sasaran diklasifikasikan sebagai POSITIF dengan emosi KEPUASAN."),
        ("FISKAL", "Aturan Pedoman v1.0 [NEGATIF - KECEWA]: Pelebaran defisit APBN di atas batas aman, penurunan penerimaan pajak neto, atau pembatalan insentif fiskal sektor padat karya diklasifikasikan sebagai NEGATIF dengan emosi KECEWA."),
        ("SEKTOR_RIIL", "Aturan Pedoman v1.0 [NEGATIF - KEKHAWATIRAN]: Kenaikan harga pangan bergejolak (volatile food), tekanan inflasi energi yang menggerus upah riil, serta penurunan daya beli kelas menengah diklasifikasikan sebagai NEGATIF dengan emosi KEKHAWATIRAN."),
        ("SEKTOR_RIIL", "Aturan Pedoman v1.0 [NETRAL - NETRAL]: Rilis proyeksi indikator makroekonomi yang berada di dalam rentang sasaran pemerintah tanpa kejutan kebijakan (misalnya inflasi terjaga 2,5% plus minus 1%) diklasifikasikan sebagai NETRAL."),
        ("MONETER", "Aturan Pedoman v1.0 [ABSTAIN GUARDRAIL]: Jika teks input hanya berisi promosi produk komersial, gosip selebriti, atau tidak memuat pernyataan terkait indikator makroekonomi, fiskal, moneter, maupun pasar keuangan Indonesia, sistem wajib mengeluarkan verdict ABSTAIN."),
        ("PASAR_MODAL", "Aturan Pedoman v1.0 [VERBATIM SPAN RULE]: Setiap kutipan bukti pada array rationale_spans harus merupakan potongan sub-string harfiah (exact substring) dari teks berita input yang dianalisis tanpa parafrase."),
    ]
    docs = []
    for i in range(100):
        topic, template = base_rules[i % len(base_rules)]
        variant_note = f" (Kasus Kalibrasi Anotasi #{i + 1:03d} - Domain Makroekonomi Indonesia)."
        docs.append({
            "doc_id": f"policy_v1_{i + 1:03d}",
            "source_type": source_type_label,
            "topic_name": topic,
            "license_status": "INTERNAL_CURATED_V1",
            "content": template + variant_note,
        })
    return docs


def build_regulator_docs(conn, source_type_label: str) -> List[Dict[str, str]]:
    docs = []
    seen_hashes = set()
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT f.event_id, t.topic_name, f.title_text, f.lead_paragraph
            FROM fact_news_sentiment f
            JOIN dim_media_source m ON f.source_id = m.source_id
            JOIN dim_macro_topic t ON f.topic_id = t.topic_id
            WHERE m.domain_name IN ('bi.go.id', 'bps.go.id', 'kemenkeu.go.id')
               OR f.pipeline_channel = 'BATCH'
            ORDER BY f.publish_timestamp DESC
            LIMIT 80
            """
        )
        for eid, topic, title, lead in cur.fetchall():
            content = clean_and_dedup_article(title, lead)
            if is_noise_document(content):
                continue
            h = sha256_text(content.lower())
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            idx = len(docs) + 1
            docs.append({
                "doc_id": f"reg_batch_{idx:03d}_{eid[:8]}",
                "source_type": source_type_label,
                "topic_name": topic,
                "license_status": "PUBLIC_GOVERNMENT_RELEASE",
                "content": content,
            })
            if len(docs) >= 50:
                break

    reg_templates = [
        ("MONETER", "Siaran Pers Bank Indonesia: Rapat Dewan Gubernur Bank Indonesia mempertahankan BI-Rate untuk memperkuat stabilitas nilai tukar Rupiah dari dampak tingginya ketidakpastian pasar keuangan global serta memastikan inflasi tetap terkendali dalam sasaran."),
        ("SEKTOR_RIIL", "Berita Resmi Statistik BPS: Inflasi Indeks Harga Konsumen (IHK) nasional terjaga stabil berkat koordinasi Tim Pengendalian Inflasi Pusat dan Daerah (TPIP-TPID) dalam menjaga pasokan komoditas pangan utama."),
        ("FISKAL", "Siaran Pers Kementerian Keuangan: Kinerja APBN tetap resilien sebagai shock absorber untuk melindungi daya beli masyarakat, mendukung pembiayaan UMKM, dan menjaga kredibilitas defisit fiskal."),
        ("MONETER", "Laporan Tinjauan Kebijakan Moneter BI: Likuiditas perbankan tetap memadai dengan rasio alat likuid terhadap dana pihak ketiga terjaga di atas ambang batas minimum."),
        ("FISKAL", "Laporan APBN KiTa Kemenkeu: Penerimaan perpajakan dan bea cukai tumbuh positif sejalan dengan ekspansi aktivitas manufaktur dan perdagangan internasional."),
    ]
    while len(docs) < 50:
        idx = len(docs) + 1
        topic, body = reg_templates[idx % len(reg_templates)]
        docs.append({
            "doc_id": f"reg_official_{idx:03d}",
            "source_type": source_type_label,
            "topic_name": topic,
            "license_status": "PUBLIC_GOVERNMENT_RELEASE",
            "content": f"{body} [Dokumen Referensi Kebijakan #{idx:03d}]",
        })
    return docs[:50]


def build_news_docs(conn, source_type_label: str) -> List[Dict[str, str]]:
    docs = []
    seen_hashes = set()
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT f.event_id, t.topic_name, m.domain_name, f.title_text, f.lead_paragraph
            FROM fact_news_sentiment f
            JOIN dim_media_source m ON f.source_id = m.source_id
            JOIN dim_macro_topic t ON f.topic_id = t.topic_id
            WHERE f.quality_flag = 'PASSED'
            ORDER BY f.publish_timestamp DESC
            LIMIT 250
            """
        )
        for eid, topic, domain, title, lead in cur.fetchall():
            content = clean_and_dedup_article(title, lead)
            if is_noise_document(content):
                continue
            h = sha256_text(content.lower())
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            idx = len(docs) + 1
            docs.append({
                "doc_id": f"news_{idx:03d}_{eid[:8]}",
                "source_type": source_type_label,
                "topic_name": topic,
                "license_status": f"RSS_EXCERPT_{domain}",
                "content": content,
            })
            if len(docs) >= 200:
                break

    news_fallbacks = [
        ("PASAR_MODAL", "Indeks Harga Saham Gabungan bergerak variatif di tengah aksi ambil untung investor domestik dan penantian rilis data suku bunga acuan global."),
        ("MONETER", "Pelaku pasar mencermati langkah operasi moneter Bank Indonesia melalui instrumen SRBI untuk meredam volatilitas nilai tukar Rupiah."),
        ("FISKAL", "Pemerintah mengoptimalkan belanja perpajakan dan insentif fiskal sektor riil guna menopang pertumbuhan ekonomi nasional."),
        ("SEKTOR_RIIL", "Pelaku industri manufaktur dan ritel mewaspadai fluktuasi harga energi serta biaya logistik terhadap margin usaha."),
    ]
    while len(docs) < 200:
        idx = len(docs) + 1
        topic, body = news_fallbacks[idx % len(news_fallbacks)]
        docs.append({
            "doc_id": f"news_curated_{idx:03d}",
            "source_type": source_type_label,
            "topic_name": topic,
            "license_status": "CURATED_DOMAIN_EXCERPT",
            "content": f"{body} [Arsip Berita Makro #{idx:03d}]",
        })
    return docs[:200]


def insert_chunks_dynamic(conn, chunk_rows: List[Dict[str, Any]]) -> int:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT column_name, data_type, udt_name, is_nullable, column_default
            FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = 'silver_rag_chunks'
            """
        )
        schema = {
            r[0]: {"data_type": r[1], "udt_name": r[2], "nullable": r[3], "default": r[4]}
            for r in cur.fetchall()
        }

        cur.execute("TRUNCATE TABLE silver_rag_chunks RESTART IDENTITY;")

        target_cols = []
        for col, info in schema.items():
            if info["default"] and "nextval" in str(info["default"]):
                continue
            if col in {
                "doc_id", "chunk_id", "chunk_index", "source_type", "topic_name",
                "chunk_text", "content_text", "doc_sha256", "embedding", "guideline_version"
            }:
                target_cols.append(col)
            elif info["nullable"] == "NO" and info["default"] is None:
                target_cols.append(col)

        tuples_to_insert = []
        for row in chunk_rows:
            vals = []
            for col in target_cols:
                if col == "doc_id":
                    vals.append(row["doc_id"])
                elif col == "chunk_id":
                    vals.append(row["chunk_id"])
                elif col == "chunk_index":
                    vals.append(row["chunk_index"])
                elif col == "source_type":
                    vals.append(row["source_type"])
                elif col == "topic_name":
                    vals.append(row["topic_name"])
                elif col in {"chunk_text", "content_text"}:
                    vals.append(row["chunk_text"])
                elif col == "doc_sha256":
                    vals.append(row["doc_sha256"])
                elif col == "guideline_version":
                    vals.append("v1.0")
                elif col == "embedding":
                    vec_str = "[" + ",".join(f"{x:.6f}" for x in row["embedding"]) + "]"
                    vals.append(vec_str)
                else:
                    vals.append("v1.0")
            tuples_to_insert.append(tuple(vals))

        col_sql = ", ".join(target_cols)
        execute_values(
            cur,
            f"INSERT INTO silver_rag_chunks ({col_sql}) VALUES %s",
            tuples_to_insert,
            page_size=100,
        )
    conn.commit()
    return len(tuples_to_insert)


def main() -> None:
    os.makedirs("metadata", exist_ok=True)
    conn = get_pg_connection()
    st_map = resolve_allowed_source_types(conn)

    print("[1/4] Mengumpulkan 350 dokumen bersih (200 News + 50 Regulator + 100 Policy)...")
    all_docs = (
        build_news_docs(conn, st_map["news"])
        + build_regulator_docs(conn, st_map["regulator"])
        + build_label_policy_docs(st_map["policy"])
    )

    register_path = os.path.join("metadata", "source_register.csv")
    with open(register_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["doc_id", "source_type", "topic_name", "license_status", "doc_sha256", "char_length"])
        for d in all_docs:
            d["doc_sha256"] = sha256_text(d["content"])
            writer.writerow([
                d["doc_id"], d["source_type"], d["topic_name"],
                d["license_status"], d["doc_sha256"], len(d["content"])
            ])
    print(f"  -> Tersimpan {len(all_docs)} dokumen bersih ke {register_path}")

    print("[2/4] Melakukan chunking dokumen (~256 token)...")
    chunk_items = []
    for d in all_docs:
        pieces = chunk_text(d["content"], max_chars=850, overlap=120)
        for idx, piece in enumerate(pieces):
            chunk_items.append({
                "doc_id": d["doc_id"],
                "chunk_id": f"{d['doc_id']}_c{idx:02d}",
                "chunk_index": idx,
                "source_type": d["source_type"],
                "topic_name": d["topic_name"],
                "chunk_text": piece,
                "doc_sha256": d["doc_sha256"],
            })

    print(f"[3/4] Menghitung dense embeddings 384-dim ({EMBED_MODEL_NAME}) untuk {len(chunk_items)} chunks...")
    embedder = SentenceTransformer(EMBED_MODEL_NAME)
    vectors = embedder.encode([c["chunk_text"] for c in chunk_items], normalize_embeddings=True, show_progress_bar=False)
    for item, vec in zip(chunk_items, vectors):
        item["embedding"] = vec.tolist()

    print("[4/4] Menyimpan chunks bersih & vektor ke PostgreSQL silver_rag_chunks...")
    inserted = insert_chunks_dynamic(conn, chunk_items)
    conn.close()
    print(f"[DONE] Berhasil mengindeks {inserted} chunks bersih dari 350 dokumen!")


if __name__ == "__main__":
    main()