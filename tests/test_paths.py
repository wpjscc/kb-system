"""路径为主的模型单测：目录名生成/重名后缀/特殊字符、路径共享、删除引用计数、集合命名、旧结构迁移。"""

from __future__ import annotations

import sqlite3

import pytest

from app import db, paths, qdrant


# ---------------------------------------------------------------- 目录名生成


def test_sanitize_keeps_chinese_and_normal_chars():
    assert paths.sanitize_dir_name("产品手册") == "产品手册"
    assert paths.sanitize_dir_name(" 产品手册 ") == "产品手册"
    assert paths.sanitize_dir_name("api-docs_v2") == "api-docs_v2"


@pytest.mark.parametrize(
    "raw",
    [
        "../x",
        "..\\..\\x",
        "/etc/passwd",
        "a/b",
        "a\\b",
        "a\x00b",
        "a\nb",
        "...",
        ".",
        "  ",
        "",
    ],
)
def test_sanitize_never_yields_path_escape(raw):
    cleaned = paths.sanitize_dir_name(raw)
    assert cleaned
    assert "/" not in cleaned and "\\" not in cleaned and "\x00" not in cleaned
    assert ".." not in cleaned
    assert not cleaned.startswith(".") and not cleaned.endswith(".")
    assert "\n" not in cleaned


def test_sanitize_dotdot_becomes_single_name():
    assert paths.sanitize_dir_name("../x") == "x"
    assert paths.sanitize_dir_name("..") == paths.FALLBACK_NAME


def test_sanitize_truncates_long_names():
    cleaned = paths.sanitize_dir_name("长" * 200)
    assert len(cleaned) == paths.MAX_NAME_LEN


# ---------------------------------------------------------------- 建目录（重名加后缀）


def test_ensure_kb_dir_creates_and_suffixes(kb_root):
    first = paths.ensure_kb_dir("产品手册", str(kb_root))
    second = paths.ensure_kb_dir("产品手册", str(kb_root))
    third = paths.ensure_kb_dir("产品手册", str(kb_root))
    assert first == str(kb_root / "产品手册")
    assert second == str(kb_root / "产品手册-2")
    assert third == str(kb_root / "产品手册-3")
    for path in (first, second, third):
        assert (kb_root / path.rsplit("/", 1)[-1]).is_dir()


def test_ensure_kb_dir_dangerous_name_stays_under_root(kb_root):
    created = paths.ensure_kb_dir("../../逃出去", str(kb_root))
    assert created.startswith(str(kb_root) + "/")
    assert ".." not in created[len(str(kb_root)) :]
    assert (kb_root / created.rsplit("/", 1)[-1]).is_dir()


def test_ensure_kb_dir_skips_existing_dirs(kb_root):
    # fixture 里已经有 demo 目录；再占住 demo-2、demo-3
    (kb_root / "demo-2").mkdir()
    (kb_root / "demo-3").mkdir()
    assert paths.ensure_kb_dir("demo", str(kb_root)) == str(kb_root / "demo-4")
    assert paths.ensure_kb_dir("demo", str(kb_root)) == str(kb_root / "demo-5")


def test_list_kb_dirs_lists_one_level_and_skips_hidden_and_escape(kb_root):
    (kb_root / ".hidden").mkdir()
    (kb_root / "demo" / "nested").mkdir()
    found = paths.list_kb_dirs(str(kb_root))
    assert str(kb_root / "demo") in found
    assert all(".hidden" not in item for item in found)
    assert all("nested" not in item for item in found)  # 只列一层
    assert str(kb_root / "escape") not in found  # 符号链接指到 /kb 外，不列


# ---------------------------------------------------------------- 集合命名


def test_collection_name_stable_and_unique():
    a = qdrant.collection_name("/kb/产品手册")
    b = qdrant.collection_name("/kb/samples")
    assert a == qdrant.collection_name("/kb/产品手册")
    assert a != b
    for name in (a, b):
        assert name.startswith("kb_")
        assert name[3:] == name[3:].lower()
        assert all(ch.isalnum() or ch in "_-" for ch in name)


# ---------------------------------------------------------------- 路径共享 API


def test_shared_path_returns_same_collection_and_state(client, kb_root):
    created = client.post("/api/kbs", json={"name": "产品手册"}).json()
    path = created["path"]
    db.update_path_state(path, status="ready", files=2, chunks=5, progress={"phase": "done"})

    second = client.post("/api/kbs", json={"name": "手册副本", "path": path}).json()
    assert second["path"] == path
    assert second["collection"] == created["collection"]
    assert second["status"] == "ready"
    assert second["files"] == 2 and second["chunks"] == 5
    assert second["progress"] == {"phase": "done"}

    listed = {item["id"]: item for item in client.get("/api/kbs").json()["items"]}
    assert listed[created["id"]]["collection"] == listed[second["id"]]["collection"]
    assert listed[created["id"]]["chunks"] == listed[second["id"]]["chunks"]


def test_kb_paths_lists_dirs_with_in_use_by(client, kb_root):
    created = client.post("/api/kbs", json={"name": "产品手册"}).json()
    second = client.post("/api/kbs", json={"name": "副本", "path": created["path"]}).json()

    body = client.get("/api/kb-paths").json()
    items = {item["path"]: item for item in body["items"]}
    assert created["path"] in items
    refs = items[created["path"]]["in_use_by"]
    assert {ref["id"] for ref in refs} == {created["id"], second["id"]}
    assert {ref["name"] for ref in refs} == {"产品手册", "副本"}
    # 没被占用的目录也有 in_use_by（空列表）
    assert items[str(kb_root / "demo")]["in_use_by"] == []


def test_delete_keeps_data_until_last_reference(client, kb_root):
    first = client.post("/api/kbs", json={"name": "A"}).json()
    path = first["path"]
    db.update_path_state(path, status="ready", files=1, chunks=3)
    db.upsert_manifest_file(path, "a.md", 1.0, 10, 3)
    second = client.post("/api/kbs", json={"name": "B", "path": path}).json()

    assert client.delete(f"/api/kbs/{second['id']}").status_code == 200
    survivor = client.get(f"/api/kbs/{first['id']}").json()
    assert survivor["status"] == "ready" and survivor["chunks"] == 3
    assert db.get_path_state(path) is not None
    assert set(db.get_manifest(path)) == {"a.md"}
    # 磁盘目录当然还在
    assert (kb_root / path.rsplit("/", 1)[-1]).is_dir()

    assert client.delete(f"/api/kbs/{first['id']}").status_code == 200
    assert db.get_path_state(path) is None
    assert db.get_manifest(path) == {}
    # 磁盘上的文档文件不删
    assert (kb_root / path.rsplit("/", 1)[-1]).is_dir()


# ---------------------------------------------------------------- 旧结构迁移


LEGACY_SCHEMA = """
CREATE TABLE kbs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    path TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL DEFAULT 'pending',
    files INTEGER NOT NULL DEFAULT 0,
    chunks INTEGER NOT NULL DEFAULT 0,
    last_error TEXT NOT NULL DEFAULT '',
    progress TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE kb_files (
    kb_id INTEGER NOT NULL,
    rel_path TEXT NOT NULL,
    mtime REAL NOT NULL,
    size INTEGER NOT NULL,
    chunks INTEGER NOT NULL DEFAULT 0,
    indexed_at TEXT NOT NULL,
    PRIMARY KEY (kb_id, rel_path)
);
"""


def _make_legacy_db(kb_root, data_dir):
    conn = sqlite3.connect(str(data_dir / "kb.sqlite"))
    try:
        conn.executescript(LEGACY_SCHEMA)
        conn.execute(
            "INSERT INTO kbs (id, name, path, status, files, chunks, last_error, progress, created_at, updated_at)"
            " VALUES (4, 'samples', ?, 'ready', 3, 4, '', '{\"phase\":\"done\"}', '2026-01-01T00:00:00+00:00',"
            " '2026-01-02T00:00:00+00:00')",
            (str(kb_root / "demo"),),
        )
        conn.execute(
            "INSERT INTO kb_files (kb_id, rel_path, mtime, size, chunks, indexed_at)"
            " VALUES (4, 'a.md', 1.0, 10, 2, '2026-01-01T00:00:00+00:00')"
        )
        conn.commit()
    finally:
        conn.close()


def test_legacy_schema_is_migrated_to_path_model(kb_root, data_dir):
    _make_legacy_db(kb_root, data_dir)
    db.init_db()

    kb = db.get_kb(4)
    assert kb is not None
    assert kb["id"] == 4 and kb["name"] == "samples"
    assert kb["path"] == str(kb_root / "demo")
    # 状态行按新规则重建：集合名由路径决定、重置成 pending、计数清零
    assert kb["collection"] == qdrant.collection_name(str(kb_root / "demo"))
    assert kb["collection"] != "kb_4"
    assert kb["status"] == "pending"
    assert kb["files"] == 0 and kb["chunks"] == 0
    assert kb["progress"] == {}
    # 旧 manifest 清空（要按新集合重新索引）
    assert db.get_manifest(str(kb_root / "demo")) == {}
    # 旧表已清掉
    conn = sqlite3.connect(str(data_dir / "kb.sqlite"))
    try:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        conn.close()
    assert "kbs_legacy" not in tables and "kb_files_legacy" not in tables


def test_legacy_migration_is_idempotent(kb_root, data_dir):
    _make_legacy_db(kb_root, data_dir)
    db.init_db()
    db.init_db()  # 再跑一次不报错、不改数据
    kb = db.get_kb(4)
    assert kb is not None and kb["path"] == str(kb_root / "demo")
    assert kb["collection"] == qdrant.collection_name(str(kb_root / "demo"))
    assert db.migrate_legacy()["migrated"] == 0
