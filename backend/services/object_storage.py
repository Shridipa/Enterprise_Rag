"""S3-compatible object storage helpers for Cloudflare R2 and AWS S3."""
import boto3
from botocore.config import Config

from ..config import settings


def _client():
    if not settings.object_storage_configured:
        raise RuntimeError("Object storage is not configured; set the OBJECT_STORAGE_* environment variables.")
    return boto3.client(
        "s3",
        endpoint_url=settings.object_storage_endpoint_url,
        aws_access_key_id=settings.object_storage_access_key_id,
        aws_secret_access_key=settings.object_storage_secret_access_key,
        region_name=settings.object_storage_region,
        config=Config(signature_version="s3v4"),
    )


def upload_pdf(content: bytes, object_key: str) -> None:
    _client().put_object(
        Bucket=settings.object_storage_bucket,
        Key=object_key,
        Body=content,
        ContentType="application/pdf",
    )


def download_pdf(object_key: str, destination_path: str) -> None:
    _client().download_file(settings.object_storage_bucket, object_key, destination_path)


def delete_pdf(object_key: str) -> None:
    _client().delete_object(Bucket=settings.object_storage_bucket, Key=object_key)
