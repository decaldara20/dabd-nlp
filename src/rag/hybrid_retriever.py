import os
import re
from typing import Any, Dict, List, Optional

import psycopg2
from sentence_transformers import SentenceTransformer

EMBED_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class HybridMacroRetriever:
    """Hybrid Retriever (Dense pgvector + Lexical tsvector) dengan Reciprocal Rank Fusion (RRF)."""

    def __init__(self, conn=None, embedder: Optional[SentenceTransformer] = None):
        self.conn = conn or self._connect_pg()
        self.embedder = embedder or SentenceTransformer(EMBED_MODEL_NAME)
        self.text_col, self.tsv_col = self._detect_schema_columns()

    @staticmethod
    def _connect_pg():
        return psycopg2.connect(
            host=os.getenv("POSTGRES_HOST", "postgres"),
            port=int(os.getenv("POSTGRES_PORT", "5432")),
            dbname=os.getenv("DW_MACRO_DB", "dw_macroekonomi"),
            user=os.environ["POSTGRES_USER"],
            password=os.environ["POSTGRES_PASSWORD"],
        )

    def _detect_schema_columns(self):
        with self.conn.cursor() as cur:
            cur.execute(
                """
                SELECT column_name, data_type
                FROM information_schema.columns
                WHERE table_schema = 'public' AND table_name = 'silver_rag_chunks'
                """
            )
            cols = dict(cur.fetchall())

        text_col = "content_text" if "content_text" in cols else "chunk_text"
        tsv_col = next((c for c, dt in cols.items() if dt == "tsvector"), None)
        return text_col, tsv_col

    def encode_query(self, query_text: str) -> str:
        vec = self.embedder.encode([query_text], normalize_embeddings=True, show_progress_bar=False)[0]
        return "[" + ",".join(f"{x:.6f}" for x in vec.tolist()) + "]"

    def _dense_search(
        self,
        vec_literal: str,
        top_k: int = 15,
        source_types: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        where_clause = ""
        params: List[Any] = [vec_literal, vec_literal, top_k]
        if source_types:
            where_clause = "WHERE source_type = ANY(%s)"
            params = [vec_literal, source_types, vec_literal, top_k]

        sql = f"""
            SELECT chunk_id, doc_id, source_type, topic_name, {self.text_col},
                   1 - (embedding <=> %s::vector) AS dense_score
            FROM silver_rag_chunks
            {where_clause}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """
        with self.conn.cursor() as cur:
            cur.execute(sql, tuple(params))
            rows = cur.fetchall()

        return [
            {
                "chunk_id": r[0],
                "doc_id": r[1],
                "source_type": r[2],
                "topic_name": r[3],
                "text": r[4],
                "dense_score": float(r[5]),
            }
            for r in rows
        ]

    def _lexical_search(
        self,
        query_text: str,
        top_k: int = 15,
        source_types: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        tokens = re.findall(r"[a-zA-Z0-9\-]{3,}", query_text.lower())
        if not tokens:
            return []
        or_query = " OR ".join(dict.fromkeys(tokens[:12]))

        tsv_expr = self.tsv_col if self.tsv_col else f"to_tsvector('simple', {self.text_col})"
        where_extra = "AND source_type = ANY(%s)" if source_types else ""
        params: List[Any] = [or_query, or_query]
        if source_types:
            params.append(source_types)
        params.append(top_k)

        sql = f"""
            SELECT chunk_id, doc_id, source_type, topic_name, {self.text_col},
                   ts_rank_cd({tsv_expr}, websearch_to_tsquery('simple', %s)) AS lex_score
            FROM silver_rag_chunks
            WHERE {tsv_expr} @@ websearch_to_tsquery('simple', %s)
              {where_extra}
            ORDER BY lex_score DESC
            LIMIT %s
        """
        with self.conn.cursor() as cur:
            cur.execute(sql, tuple(params))
            rows = cur.fetchall()

        return [
            {
                "chunk_id": r[0],
                "doc_id": r[1],
                "source_type": r[2],
                "topic_name": r[3],
                "text": r[4],
                "lex_score": float(r[5]),
            }
            for r in rows
        ]

    @staticmethod
    def _rerank_candidates(query_text: str, candidates: List[Dict[str, Any]], top_n: int) -> List[Dict[str, Any]]:
        """Reranker ringan menggabungkan skor RRF, kemiripan kosinus, dan tumpang tindih istilah kunci."""
        q_terms = set(re.findall(r"[a-zA-Z0-9\-]{3,}", query_text.lower()))
        for item in candidates:
            d_terms = set(re.findall(r"[a-zA-Z0-9\-]{3,}", item["text"].lower()))
            overlap = (len(q_terms & d_terms) / len(q_terms)) if q_terms else 0.0
            dense_s = item.get("dense_score", 0.0)
            rrf_s = item.get("rrf_score", 0.0)
            item["rerank_score"] = round((0.50 * rrf_s * 30.0) + (0.35 * dense_s) + (0.15 * overlap), 4)

        candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
        return candidates[:top_n]

    def retrieve(
        self,
        query_text: str,
        top_k_final: int = 5,
        rrf_k: int = 60,
        use_dense: bool = True,
        use_lexical: bool = True,
        use_reranker: bool = True,
        source_types: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Menjalankan Hybrid Retrieval (mendukung ablasi A1-A4: Dense-only, BM25-only, Hybrid, +Reranker)."""
        vec_literal = self.encode_query(query_text) if use_dense else None
        dense_hits = self._dense_search(vec_literal, top_k=15, source_types=source_types) if use_dense else []
        lex_hits = self._lexical_search(query_text, top_k=15, source_types=source_types) if use_lexical else []

        fused: Dict[int, Dict[str, Any]] = {}
        for rank, item in enumerate(dense_hits, start=1):
            cid = item["chunk_id"]
            fused[cid] = {**item, "lex_score": 0.0, "rrf_score": 1.0 / (rrf_k + rank)}

        for rank, item in enumerate(lex_hits, start=1):
            cid = item["chunk_id"]
            if cid in fused:
                fused[cid]["lex_score"] = item["lex_score"]
                fused[cid]["rrf_score"] += 1.0 / (rrf_k + rank)
            else:
                fused[cid] = {**item, "dense_score": 0.0, "rrf_score": 1.0 / (rrf_k + rank)}

        ranked = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)
        if use_reranker:
            return self._rerank_candidates(query_text, ranked[:12], top_n=top_k_final)
        return ranked[:top_k_final]

    def retrieve_grounded_bundle(self, news_text: str) -> Dict[str, Any]:
        """Mengambil 3 aturan pedoman pelabelan + 3 bukti domain makroekonomi secara terpisah."""
        policies = self.retrieve(news_text, top_k_final=3, source_types=["train_policy"])
        evidences = self.retrieve(news_text, top_k_final=3, source_types=["news", "regulator"])
        max_dense = max([e.get("dense_score", 0.0) for e in evidences], default=0.0)
        return {
            "policy_rules": policies,
            "domain_evidences": evidences,
            "max_evidence_similarity": round(max_dense, 4),
        }