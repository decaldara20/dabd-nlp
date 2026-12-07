import os
import tempfile
from minio import Minio
from optimum.onnxruntime import ORTModelForSequenceClassification, ORTQuantizer
from optimum.onnxruntime.configuration import AutoQuantizationConfig
from transformers import AutoTokenizer


CANDIDATE_MODELS = [
    "intanm/indonesian-financial-sentiment-analysis",
    "mdhugol/indonesia-bert-sentiment-classification",
]
ARTIFACT_PREFIX = "indobert-onnx-int8-v1"


def main() -> None:
    s3_endpoint = os.getenv("S3_ENDPOINT", "minio:9000")
    client = Minio(
        s3_endpoint,
        access_key=os.environ["MINIO_ROOT_USER"],
        secret_key=os.environ["MINIO_ROOT_PASSWORD"],
        secure=False,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        fp32_dir = os.path.join(tmpdir, "fp32")
        int8_dir = os.path.join(tmpdir, "int8")

        loaded_model_id = None
        for model_id in CANDIDATE_MODELS:
            try:
                print(f"[1/3] Mengunduh & mengekspor {model_id} ke ONNX FP32...")
                tokenizer = AutoTokenizer.from_pretrained(model_id)
                ort_model = ORTModelForSequenceClassification.from_pretrained(model_id, export=True)
                ort_model.save_pretrained(fp32_dir)
                tokenizer.save_pretrained(fp32_dir)
                loaded_model_id = model_id
                break
            except Exception as exc:
                print(f"[WARN] Gagal memuat {model_id}: {exc}")

        if not loaded_model_id:
            raise RuntimeError("Seluruh kandidat model IndoBERT gagal diunduh.")

        print("[2/3] Melakukan Dynamic Quantization ke ONNX INT8...")
        quantizer = ORTQuantizer.from_pretrained(fp32_dir)
        qconfig = AutoQuantizationConfig.avx2(is_static=False, per_channel=False)
        quantizer.quantize(save_dir=int8_dir, quantization_config=qconfig)
        tokenizer.save_pretrained(int8_dir)

        print(f"[3/3] Mengunggah artefak ONNX INT8 ({loaded_model_id}) ke s3://macro-models/{ARTIFACT_PREFIX}/...")
        for fname in os.listdir(int8_dir):
            fpath = os.path.join(int8_dir, fname)
            if os.path.isfile(fpath):
                client.fput_object("macro-models", f"{ARTIFACT_PREFIX}/{fname}", fpath)
                print(f"  -> Uploaded: {ARTIFACT_PREFIX}/{fname}")

    print("[DONE] Model IndoBERT ONNX INT8 siap digunakan oleh Stream Consumer.")


if __name__ == "__main__":
    main()