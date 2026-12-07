import os
from minio import Minio
from minio.lifecycleconfig import LifecycleConfig, Rule, Expiration
from minio.commonconfig import ENABLED, Filter


def main() -> None:
    endpoint = os.getenv("S3_ENDPOINT", "s3-store:4566")
    client = Minio(
        endpoint,
        access_key=os.environ["MINIO_ROOT_USER"],
        secret_key=os.environ["MINIO_ROOT_PASSWORD"],
        secure=False,
    )

    buckets = ["macro-bronze", "macro-silver", "macro-models", "macro-backups"]
    for bucket in buckets:
        if not client.bucket_exists(bucket):
            client.make_bucket(bucket)
            print(f"[OK] Bucket S3 dibuat: {bucket}")
        else:
            print(f"[SKIP] Bucket S3 sudah ada: {bucket}")

    retention_rules = {
        "macro-bronze": 90,
        "macro-silver": 365,
    }
    for bucket, days in retention_rules.items():
        try:
            config = LifecycleConfig(
                [
                    Rule(
                        ENABLED,
                        rule_filter=Filter(prefix=""),
                        rule_id=f"expire-{days}d",
                        expiration=Expiration(days=days),
                    )
                ]
            )
            client.set_bucket_lifecycle(bucket, config)
            print(f"[OK] Aturan retensi {days} hari diterapkan pada {bucket}")
        except Exception as exc:
            print(f"[WARN] Aturan retensi dilewati pada {bucket}: {exc}")


if __name__ == "__main__":
    main()