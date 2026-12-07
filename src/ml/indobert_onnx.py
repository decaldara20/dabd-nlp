import json
import os
import tempfile
from typing import Dict, List
import numpy as np
from minio import Minio


class IndoBertOnnxScorer:
    """Fast-Path ML Inference Engine menggunakan ONNX Runtime INT8 dari S3 Model Registry."""

    def __init__(self, artifact_prefix: str = "indobert-onnx-int8-v1"):
        self.artifact_prefix = artifact_prefix
        self.model_version = "lexical-fallback-v1"
        self.session = None
        self.tokenizer = None
        self.label_indices = {"NEGATIF": 0, "NETRAL": 1, "POSITIF": 2}
        self._load_from_s3_registry()

    def _parse_id2label(self, config_path: str) -> None:
        if not os.path.exists(config_path):
            return
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        id2label = cfg.get("id2label", {})
        for idx_str, lbl in id2label.items():
            idx = int(idx_str)
            low = str(lbl).lower()
            if "neg" in low or lbl == "LABEL_2":
                self.label_indices["NEGATIF"] = idx
            elif "pos" in low or lbl == "LABEL_0":
                self.label_indices["POSITIF"] = idx
            elif "neu" in low or "net" in low or lbl == "LABEL_1":
                self.label_indices["NETRAL"] = idx

    def _load_from_s3_registry(self) -> None:
        try:
            import onnxruntime as ort
            from transformers import AutoTokenizer

            s3_endpoint = os.getenv("S3_ENDPOINT", "minio:9000")
            client = Minio(
                s3_endpoint,
                access_key=os.environ["MINIO_ROOT_USER"],
                secret_key=os.environ["MINIO_ROOT_PASSWORD"],
                secure=False,
            )

            local_dir = os.path.join(tempfile.gettempdir(), self.artifact_prefix)
            os.makedirs(local_dir, exist_ok=True)

            objects = list(client.list_objects("macro-models", prefix=f"{self.artifact_prefix}/", recursive=True))
            if not objects:
                return

            for obj in objects:
                fname = os.path.basename(obj.object_name)
                if fname:
                    client.fget_object("macro-models", obj.object_name, os.path.join(local_dir, fname))

            onnx_path = os.path.join(local_dir, "model_quantized.onnx")
            if os.path.exists(onnx_path):
                self._parse_id2label(os.path.join(local_dir, "config.json"))
                self.tokenizer = AutoTokenizer.from_pretrained(local_dir)
                self.session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
                self.model_version = self.artifact_prefix
        except Exception as exc:
            print(f"[WARN] Gagal memuat ONNX INT8 dari S3 ({exc}), menggunakan lexical fallback.")
            self.session = None

    @staticmethod
    def _derive_emotion(sentiment: str, text: str) -> str:
        t = text.lower()
        if sentiment == "POSITIF":
            return "OPTIMISME" if any(k in t for k in ["tumbuh", "naik", "rebound", "surplus", "menguat", "borong"]) else "KEPUASAN"
        if sentiment == "NEGATIF":
            return "KEKHAWATIRAN" if any(k in t for k in ["risiko", "waspada", "ancam", "tekanan", "inflasi", "anjlok"]) else "KECEWA"
        return "NETRAL"

    def predict_batch(self, texts: List[str], chunk_size: int = 4) -> List[Dict]:
        results = []
        if self.session is not None and self.tokenizer is not None:
            valid_inputs = {inp.name for inp in self.session.get_inputs()}
            idx_pos = self.label_indices["POSITIF"]
            idx_neg = self.label_indices["NEGATIF"]
            idx_net = self.label_indices["NETRAL"]

            for start_i in range(0, len(texts), chunk_size):
                sub_texts = texts[start_i : start_i + chunk_size]
                encoded = self.tokenizer(
                    sub_texts,
                    padding=True,
                    truncation=True,
                    max_length=128,
                    return_tensors="np",
                )
                ort_inputs = {k: v.astype(np.int64) for k, v in encoded.items() if k in valid_inputs}
                logits = self.session.run(None, ort_inputs)[0]
                exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
                probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

                for idx, prob in enumerate(probs):
                    p_pos = float(prob[idx_pos])
                    p_neg = float(prob[idx_neg])
                    p_net = float(prob[idx_net])
                    scores_map = {"POSITIF": p_pos, "NEGATIF": p_neg, "NETRAL": p_net}
                    sentiment = max(scores_map, key=scores_map.get)
                    confidence = scores_map[sentiment]
                    continuous_score = p_pos - p_neg

                    results.append({
                        "predicted_sentiment": sentiment,
                        "sentiment_score": round(continuous_score, 3),
                        "confidence_score": round(confidence, 3),
                        "primary_emotion": self._derive_emotion(sentiment, sub_texts[idx]),
                        "model_version": self.model_version,
                    })
            return results

        # Fallback deterministik jika artefak ONNX belum diekspor
        pos_words = ["menguat", "surplus", "tumbuh", "rebound", "stabil", "positif", "borong", "net buy"]
        neg_words = ["melemah", "anjlok", "defisit", "inflasi naik", "resesi", "tekanan", "net sell", "koreksi"]
        for txt in texts:
            low = txt.lower()
            p_hit = sum(1 for w in pos_words if w in low)
            n_hit = sum(1 for w in neg_words if w in low)
            if p_hit > n_hit:
                sent, score, conf = "POSITIF", 0.680, 0.780
            elif n_hit > p_hit:
                sent, score, conf = "NEGATIF", -0.680, 0.780
            else:
                sent, score, conf = "NETRAL", 0.000, 0.720
            results.append({
                "predicted_sentiment": sent,
                "sentiment_score": score,
                "confidence_score": conf,
                "primary_emotion": self._derive_emotion(sent, txt),
                "model_version": self.model_version,
            })
        return results