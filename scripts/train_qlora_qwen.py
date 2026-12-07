import json
import os
from typing import Dict, List

import torch
from datasets import Dataset
from minio import Minio
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)

BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_ARTIFACT_PREFIX = "qwen25-qlora-usecase-b-v1"

SYSTEM_PROMPT = (
    "Anda adalah analis makroekonomi Indonesia. Klasifikasikan sentimen berita "
    "(POSITIF, NEGATIF, NETRAL, AMBIGU) dan emosi primer (OPTIMISME, KEPUASAN, NETRAL, "
    "KEKHAWATIRAN, KECEWA) secara ketat berdasarkan konteks RAG, sertakan kutipan bukti "
    "harfiah (verbatim rationale_spans) dari teks input, atau keluarkan verdict ABSTAIN jika "
    "teks di luar domain makroekonomi. Balas HANYA dengan objek JSON valid."
)


def load_jsonl(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def format_chat_example(row: Dict, tokenizer) -> Dict:
    target_json = json.dumps(
        {
            "sentiment": row["gold_sentiment"],
            "primary_emotion": row["gold_emotion"],
            "confidence": 0.90,
            "rationale_spans": row["gold_spans"],
            "guideline_version": row["guideline_version"],
            "verdict": row["gold_verdict"],
            "abstain_reason": "OUT_OF_DOMAIN" if row["gold_verdict"] == "ABSTAIN" else None,
        },
        ensure_ascii=False,
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Teks Berita:\n{row['input_text']}"},
        {"role": "assistant", "content": target_json},
    ]
    full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    tokenized = tokenizer(full_text, truncation=True, max_length=512)
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized


def upload_adapter_to_s3(local_dir: str) -> None:
    if not os.getenv("MINIO_ROOT_USER"):
        print("[INFO] Variabel S3 tidak diset; adaptor tersimpan lokal di:", local_dir)
        return
    client = Minio(
        os.getenv("S3_ENDPOINT", "localhost:9000"),
        access_key=os.environ["MINIO_ROOT_USER"],
        secret_key=os.environ["MINIO_ROOT_PASSWORD"],
        secure=False,
    )
    for fname in os.listdir(local_dir):
        fpath = os.path.join(local_dir, fname)
        if os.path.isfile(fpath):
            client.fput_object("macro-models", f"{ADAPTER_ARTIFACT_PREFIX}/{fname}", fpath)
            print(f"  -> Uploaded to S3: {ADAPTER_ARTIFACT_PREFIX}/{fname}")


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "GPU CUDA tidak terdeteksi pada mesin ini. Jalankan skrip QLoRA ini pada "
            "Google Colab (Runtime -> T4 GPU gratis) dengan mengunggah folder data/splits/."
        )

    os.makedirs("artifacts/qwen25-qlora-adapter", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_rows = load_jsonl("data/splits/train.jsonl")
    val_rows = load_jsonl("data/splits/val.jsonl")

    train_ds = Dataset.from_list([format_chat_example(r, tokenizer) for r in train_rows])
    val_ds = Dataset.from_list([format_chat_example(r, tokenizer) for r in val_rows])

    training_args = TrainingArguments(
        output_dir="artifacts/qwen25-qlora-checkpoints",
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        num_train_epochs=3,
        learning_rate=2e-4,
        fp16=True,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        seed=42,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, pad_to_multiple_of=8),
    )

    train_result = trainer.train()
    eval_metrics = trainer.evaluate()

    adapter_dir = "artifacts/qwen25-qlora-adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    summary = {
        "base_model": BASE_MODEL_ID,
        "qlora_config": {"r": 16, "lora_alpha": 32, "quantization": "4bit-nf4", "seed": 42},
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "train_loss": round(float(train_result.training_loss), 4),
        "eval_loss": round(float(eval_metrics["eval_loss"]), 4),
    }
    with open("reports/qlora_training_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    upload_adapter_to_s3(adapter_dir)
    print("[DONE] Pelatihan QLoRA selesai:", json.dumps(summary))


if __name__ == "__main__":
    main()