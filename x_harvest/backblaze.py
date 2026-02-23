from __future__ import annotations

import json
from typing import Any

from .config import BackblazeConfig


class BackblazeUploader:
    def __init__(self, cfg: BackblazeConfig):
        import boto3

        self.cfg = cfg
        self.client = boto3.client(
            "s3",
            endpoint_url=cfg.endpoint,
            aws_access_key_id=cfg.key_id,
            aws_secret_access_key=cfg.application_key,
            region_name=cfg.region,
        )

    def upload_json(self, key: str, payload: dict[str, Any]) -> str:
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.client.put_object(
            Bucket=self.cfg.bucket,
            Key=key,
            Body=body,
            ContentType="application/json",
        )
        return key

    def download_json(self, key: str) -> dict[str, Any] | None:
        from botocore.exceptions import ClientError

        try:
            response = self.client.get_object(Bucket=self.cfg.bucket, Key=key)
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code")
            if code in {"404", "NoSuchKey", "NotFound"}:
                return None
            raise

        body = response["Body"].read().decode("utf-8")
        if not body.strip():
            return None
        return json.loads(body)
