"""pytest 公共夹具：用 tmp_path 造一个假的知识库根目录（KB_ROOT）与数据目录（DATA_DIR）。"""

from __future__ import annotations

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


@pytest.fixture
def kb_root(tmp_path, monkeypatch):
    """临时 KB_ROOT：包含合法子目录 demo 与指向根目录外的符号链接 escape。"""
    root = tmp_path / "kb"
    root.mkdir()
    (root / "demo").mkdir()
    (root / "demo" / "a.md").write_text("hello\n", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("outside\n", encoding="utf-8")
    (root / "escape").symlink_to(outside)

    data_dir = tmp_path / "data"
    data_dir.mkdir()

    monkeypatch.setenv("KB_ROOT", str(root))
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    # 依赖指向不可达端口：单测不依赖 qdrant / ollama
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("PROBE_TIMEOUT", "0.5")
    # 单测不起后台索引 worker（不然 CREATE/resync 后的状态会被真实同步改写）
    monkeypatch.setenv("INDEXER_ENABLED", "0")
    return root


@pytest.fixture
def data_dir(kb_root, tmp_path):
    return tmp_path / "data"


@pytest.fixture
def client(kb_root):
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as c:
        yield c
