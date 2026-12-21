"""接口单测：health、/api/kbs CRUD、路径守卫 → 400。"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from app import qdrant


# ---------- health ----------


def test_health_dependencies_unreachable_returns_false_not_500(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body == {"ok": True, "qdrant": False, "ollama": False}


def test_health_ok_is_true_even_when_deps_down(client):
    assert client.get("/api/health").json()["ok"] is True


# ---------- 路径守卫（HTTP 层） ----------


@pytest.mark.parametrize(
    "case",
    ["relative", "etc", "dotdot", "missing", "symlink"],
)
def test_invalid_path_returns_400(client, kb_root, case):
    paths = {
        "relative": "demo",
        "etc": "/etc",
        "dotdot": f"{kb_root}/../etc",
        "missing": f"{kb_root}/no-such-dir",
        "symlink": f"{kb_root}/escape",
    }
    resp = client.post("/api/kbs", json={"name": "x", "path": paths[case]})
    assert resp.status_code == 400, (case, resp.status_code, resp.text)
    detail = resp.json()["detail"]
    assert any("\u4e00" <= ch <= "\u9fff" for ch in detail), f"原因应为中文: {detail}"


def test_kb_root_itself_rejected(client, kb_root):
    resp = client.post("/api/kbs", json={"name": "root", "path": str(kb_root)})
    assert resp.status_code == 400
    assert "根目录" in resp.json()["detail"]


def test_empty_name_rejected(client, kb_root):
    resp = client.post("/api/kbs", json={"name": "  ", "path": f"{kb_root}/demo"})
    assert resp.status_code == 400
    assert "名称" in resp.json()["detail"]


def test_valid_path_returns_201(client, kb_root):
    resp = client.post("/api/kbs", json={"name": "demo", "path": f"{kb_root}/demo"})
    assert resp.status_code == 201, resp.text
    kb = resp.json()
    assert isinstance(kb["id"], int)
    assert kb["name"] == "demo"
    assert kb["path"] == str(kb_root / "demo")
    assert kb["collection"] == qdrant.collection_name(str(kb_root / "demo"))
    assert kb["status"] == "pending"
    assert kb["files"] == 0
    assert kb["chunks"] == 0
    assert kb["last_error"] == ""
    assert kb["progress"] == {}
    assert kb["created_at"] and kb["updated_at"]


def test_name_only_creates_dir_under_kb_root(client, kb_root):
    resp = client.post("/api/kbs", json={"name": "产品手册"})
    assert resp.status_code == 201, resp.text
    kb = resp.json()
    expected = str(kb_root / "产品手册")
    assert kb["path"] == expected
    assert (kb_root / "产品手册").is_dir()
    assert kb["collection"] == qdrant.collection_name(expected)


def test_same_name_gets_suffix_dir(client, kb_root):
    first = client.post("/api/kbs", json={"name": "产品手册"}).json()
    second = client.post("/api/kbs", json={"name": "产品手册"}).json()
    third = client.post("/api/kbs", json={"name": "产品手册"}).json()
    assert first["path"] == str(kb_root / "产品手册")
    assert second["path"] == str(kb_root / "产品手册-2")
    assert third["path"] == str(kb_root / "产品手册-3")
    assert first["id"] != second["id"]
    for name in ("产品手册", "产品手册-2", "产品手册-3"):
        assert (kb_root / name).is_dir()


def test_name_with_dangerous_chars_stays_inside_kb_root(client, kb_root):
    for name in ("../../x", "/etc/passwd", "..", "a\\b", "a\x00b", "..."):
        resp = client.post("/api/kbs", json={"name": name})
        assert resp.status_code == 201, (name, resp.status_code, resp.text)
        path = resp.json()["path"]
        assert path.startswith(str(kb_root) + "/"), (name, path)
        assert ".." not in path[len(str(kb_root)) :], (name, path)
        assert Path(path).parent == kb_root


def test_same_path_is_shared_not_409(client, kb_root):
    first = client.post("/api/kbs", json={"name": "demo", "path": f"{kb_root}/demo"}).json()
    resp = client.post("/api/kbs", json={"name": "demo2", "path": f"{kb_root}/demo"})
    assert resp.status_code == 201, resp.text
    second = resp.json()
    assert second["id"] != first["id"]
    assert second["path"] == first["path"]
    assert second["collection"] == first["collection"]


# ---------- CRUD 与持久化 ----------


def test_list_get_delete_crud(client, kb_root):
    created = client.post("/api/kbs", json={"name": "demo", "path": f"{kb_root}/demo"}).json()
    kb_id = created["id"]

    listed = client.get("/api/kbs").json()
    assert listed["total"] == 1
    assert [item["id"] for item in listed["items"]] == [kb_id]

    got = client.get(f"/api/kbs/{kb_id}")
    assert got.status_code == 200
    assert got.json()["name"] == "demo"

    deleted = client.delete(f"/api/kbs/{kb_id}")
    assert deleted.status_code == 200
    assert deleted.json() == {"ok": True, "id": kb_id}

    assert client.get("/api/kbs").json() == {"items": [], "total": 0}
    assert client.get(f"/api/kbs/{kb_id}").status_code == 404
    assert client.delete(f"/api/kbs/{kb_id}").status_code == 404


def test_resync_sets_pending(client, kb_root, monkeypatch):
    kb = client.post("/api/kbs", json={"name": "demo", "path": f"{kb_root}/demo"}).json()
    kb_id = kb["id"]

    # 模拟索引完成后的状态（状态与计数存在该路径的 kb_paths 行上）
    from app import db

    db.update_path_state(
        kb["path"],
        status="ready",
        files=3,
        chunks=12,
        last_error="之前的错误",
        progress={"files_done": 3, "files_total": 3, "chunks_done": 12},
    )

    resp = client.post(f"/api/kbs/{kb_id}/resync")
    assert resp.status_code == 200, resp.text
    after = resp.json()
    assert after["status"] == "pending"
    assert after["last_error"] == ""
    assert after["progress"] == {}
    # 已索引的计数保留到下次索引刷新
    assert after["files"] == 3
    assert after["chunks"] == 12

    assert client.post("/api/kbs/999999/resync").status_code == 404


def test_data_persisted_in_sqlite(client, kb_root, data_dir):
    kb = client.post("/api/kbs", json={"name": "demo", "path": f"{kb_root}/demo"}).json()

    db_file = data_dir / "kb.sqlite"
    assert db_file.exists()

    conn = sqlite3.connect(str(db_file))
    try:
        row = conn.execute(
            "SELECT id, name, path, created_at FROM kbs WHERE id = ?",
            (kb["id"],),
        ).fetchone()
        state = conn.execute(
            "SELECT path, collection, status, files, chunks, last_error, progress"
            " FROM kb_paths WHERE path = ?",
            (kb["path"],),
        ).fetchone()
    finally:
        conn.close()
    assert row is not None
    assert row[1] == "demo"
    assert row[2] == str(kb_root / "demo")
    assert row[3]
    assert state is not None
    assert state[0] == str(kb_root / "demo")
    assert state[1] == qdrant.collection_name(str(kb_root / "demo"))
    assert state[2] == "pending"
    assert json.loads(state[6]) == {}


def test_data_survives_app_restart(kb_root):
    """新建一个 TestClient（相当于进程重启）后，之前的数据仍在。"""
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as first:
        created = first.post("/api/kbs", json={"name": "demo", "path": f"{kb_root}/demo"})
        assert created.status_code == 201
        kb_id = created.json()["id"]

    with TestClient(app) as second:
        listed = second.get("/api/kbs").json()
        assert [item["id"] for item in listed["items"]] == [kb_id]
        assert second.get(f"/api/kbs/{kb_id}").json()["name"] == "demo"


def test_index_page(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "kb-system" in resp.text
