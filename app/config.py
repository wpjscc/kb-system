"""配置：全部从环境变量读取（每次调用现读，方便测试用 monkeypatch 注入）。"""

from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_KB_ROOT = "/kb"
DEFAULT_DATA_DIR = "/data"
DEFAULT_QDRANT_URL = "http://qdrant:6333"
DEFAULT_OLLAMA_URL = "http://host.docker.internal:11434"
DEFAULT_EMBED_MODEL = "nomic-embed-text"
DEFAULT_CHAT_PROVIDER = "ollama"
DEFAULT_CHAT_MODEL = "qwen2.5:7b"
DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"
DEFAULT_PROBE_TIMEOUT = 2.0
DEFAULT_INDEX_INTERVAL = 60.0
DEFAULT_MAX_FILE_BYTES = 5 * 1024 * 1024
DEFAULT_PREVIEW_MAX_BYTES = 1024 * 1024
DEFAULT_UPLOAD_MAX_BYTES = 50 * 1024 * 1024
DEFAULT_UNZIP_MAX_FILES = 1000
DEFAULT_UNZIP_MAX_BYTES = 200 * 1024 * 1024
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 100
DEFAULT_EMBED_BATCH_SIZE = 32
DEFAULT_VECTOR_WEIGHT = 0.7


@dataclass(frozen=True)
class Settings:
    kb_root: str
    data_dir: str
    qdrant_url: str
    ollama_url: str
    embed_model: str
    chat_provider: str
    chat_model: str
    deepseek_api_key: str
    deepseek_base_url: str
    deepseek_model: str
    probe_timeout: float
    index_interval_seconds: float
    indexer_enabled: bool
    max_file_bytes: int
    preview_max_bytes: int
    upload_max_bytes: int
    unzip_max_files: int
    unzip_max_bytes: int
    chunk_size: int
    chunk_overlap: int
    embed_batch_size: int
    vector_weight: float


def _float_env(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def _int_env(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(float(raw))
    except ValueError:
        return default
    return value if value >= minimum else default


def _bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    return default


def _weight_env(name: str, default: float) -> float:
    """0~1 的权重（0 也合法，所以不能复用 _float_env）。"""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    if value < 0 or value > 1:
        return default
    return value


def get_settings() -> Settings:
    """现读环境变量，返回一份不可变配置。"""
    kb_root = os.environ.get("KB_ROOT", DEFAULT_KB_ROOT).strip() or DEFAULT_KB_ROOT
    kb_root = "/" if kb_root == "/" else kb_root.rstrip("/")
    return Settings(
        kb_root=kb_root,
        data_dir=os.environ.get("DATA_DIR", DEFAULT_DATA_DIR).strip() or DEFAULT_DATA_DIR,
        qdrant_url=(os.environ.get("QDRANT_URL", DEFAULT_QDRANT_URL).strip() or DEFAULT_QDRANT_URL).rstrip("/"),
        ollama_url=(os.environ.get("OLLAMA_URL", DEFAULT_OLLAMA_URL).strip() or DEFAULT_OLLAMA_URL).rstrip("/"),
        embed_model=os.environ.get("EMBED_MODEL", DEFAULT_EMBED_MODEL).strip() or DEFAULT_EMBED_MODEL,
        chat_provider=(os.environ.get("CHAT_PROVIDER", DEFAULT_CHAT_PROVIDER).strip() or DEFAULT_CHAT_PROVIDER).lower(),
        chat_model=os.environ.get("CHAT_MODEL", DEFAULT_CHAT_MODEL).strip() or DEFAULT_CHAT_MODEL,
        deepseek_api_key=os.environ.get("DEEPSEEK_API_KEY", "").strip(),
        deepseek_base_url=(
            os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_DEEPSEEK_BASE_URL).strip()
            or DEFAULT_DEEPSEEK_BASE_URL
        ).rstrip("/"),
        deepseek_model=(
            os.environ.get("DEEPSEEK_MODEL", DEFAULT_DEEPSEEK_MODEL).strip()
            or DEFAULT_DEEPSEEK_MODEL
        ),
        probe_timeout=_float_env("PROBE_TIMEOUT", DEFAULT_PROBE_TIMEOUT),
        index_interval_seconds=_float_env("INDEX_INTERVAL_SECONDS", DEFAULT_INDEX_INTERVAL),
        indexer_enabled=_bool_env("INDEXER_ENABLED", True),
        max_file_bytes=_int_env("MAX_FILE_BYTES", DEFAULT_MAX_FILE_BYTES, minimum=1),
        preview_max_bytes=_int_env("PREVIEW_MAX_BYTES", DEFAULT_PREVIEW_MAX_BYTES, minimum=1),
        upload_max_bytes=_int_env("UPLOAD_MAX_BYTES", DEFAULT_UPLOAD_MAX_BYTES, minimum=1),
        unzip_max_files=_int_env("UNZIP_MAX_FILES", DEFAULT_UNZIP_MAX_FILES, minimum=1),
        unzip_max_bytes=_int_env("UNZIP_MAX_BYTES", DEFAULT_UNZIP_MAX_BYTES, minimum=1),
        chunk_size=_int_env("CHUNK_SIZE", DEFAULT_CHUNK_SIZE, minimum=100),
        chunk_overlap=_int_env("CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP, minimum=0),
        embed_batch_size=_int_env("EMBED_BATCH_SIZE", DEFAULT_EMBED_BATCH_SIZE, minimum=1),
        vector_weight=_weight_env("VECTOR_WEIGHT", DEFAULT_VECTOR_WEIGHT),
    )
