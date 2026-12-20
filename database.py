"""Shared Qdrant connection settings for ingestion, retrieval and evaluation."""

import os
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv
from qdrant_client import QdrantClient

load_dotenv(Path(__file__).with_name(".env"), interpolate=False)

DB_PATH = ".qdrant"


def service_settings(url_name, key_name):
    url = os.getenv(url_name, "").strip().rstrip("/")
    key = os.getenv(key_name, "").strip()
    if not url and not key:
        return None
    parsed = urlsplit(url)
    if not key or parsed.scheme != "https" or not parsed.hostname or parsed.username is not None:
        raise ValueError(f"Configure both an HTTPS {url_name} and {key_name}.")
    return url, key


def cloud_settings():
    return service_settings("QDRANT_URL", "QDRANT_API_KEY")


def open_database():
    settings = cloud_settings()
    if settings is None:
        return QdrantClient(path=DB_PATH)
    url, key = settings
    return QdrantClient(url=url, api_key=key, timeout=30)
