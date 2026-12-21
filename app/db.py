"""sqlite 元数据存储：DATA_DIR/kb.sqlite，标准库 sqlite3，建表与旧结构迁移都幂等。

表：
- kbs：知识库条目（id / name / path / created_at / updated_at）；多个条目可以指向同一个 path（共享向量库）；
- kb_paths：按路径存同步状态与集合名（path 主键，collection 由 path 决定）；
- kb_files：按路径存 manifest（rel_path / mtime / size / chunks / indexed_at）。

旧结构（kbs 带 status/files/chunks、kb_files 按 kb_id）在第一次连接时原地迁移成新结构：
条目信息保留，路径状态按「pending + 空 manifest」重建，等后台 worker 用新集合名重新索引。
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from . import qdrant
from .config import get_settings

SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS kbs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        path TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS kb_paths (
        path TEXT PRIMARY KEY,
        collection TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending',
        files INTEGER NOT NULL DEFAULT 0,
        chunks INTEGER NOT NULL DEFAULT 0,
        last_error TEXT NOT NULL DEFAULT '',
        progress TEXT NOT NULL DEFAULT '{}',
        last_indexed_at TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS kb_files (
        path TEXT NOT NULL,
        rel_path TEXT NOT NULL,
        mtime REAL NOT NULL,
        size INTEGER NOT NULL,
        chunks INTEGER NOT NULL DEFAULT 0,
        indexed_at TEXT NOT NULL,
        PRIMARY KEY (path, rel_path)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_kbs_path ON kbs(path)",
)

VALID_STATUSES = ("pending", "syncing", "ready", "failed")
# 同步状态与集合名的可更新字段（路径状态行）
UPDATABLE_PATH_FIELDS = (
    "collection",
    "status",
    "files",
    "chunks",
    "last_error",
    "progress",
    "last_indexed_at",
)
UPDATABLE_KB_FIELDS = ("name",)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def db_path() -> str:
    data_dir = get_settings().data_dir
    os.makedirs(data_dir, exist_ok=True)
    return os.path.join(data_dir, "kb.sqlite")


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {row["name"] for row in rows}


def _migrate_legacy(conn: sqlite3.Connection) -> dict[str, Any]:
    """旧结构 → 新结构。没有旧结构时什么都不做（幂等）。

    旧结构特征：kbs 表带 status 列（同步状态直接存在条目上），kb_files 以 kb_id 为键。
    迁移后：条目只留 id/name/path/created_at/updated_at；每个 path 一行 kb_paths
    （collection = qdrant.collection_name(path)，状态重置为 pending、计数清零），
    manifest 清空，让 worker 用新集合名全量重索引。
    """
    columns = _table_columns(conn, "kbs")
    if not columns or "status" not in columns:
        return {"migrated": 0, "legacy_collections": [], "paths": []}

    legacy_kbs = [dict(row) for row in conn.execute("SELECT * FROM kbs ORDER BY id").fetchall()]
    file_columns = _table_columns(conn, "kb_files")
    has_legacy_files = "kb_id" in file_columns

    conn.execute("ALTER TABLE kbs RENAME TO kbs_legacy")
    if has_legacy_files:
        conn.execute("ALTER TABLE kb_files RENAME TO kb_files_legacy")
    for statement in SCHEMA_STATEMENTS:
        conn.execute(statement)

    ts = now_iso()
    legacy_collections: list[str] = []
    paths: list[str] = []
    seen: set[str] = set()
    for row in legacy_kbs:
        kb_id = int(row["id"])
        path = str(row["path"])
        created_at = row.get("created_at") or ts
        updated_at = row.get("updated_at") or ts
        conn.execute(
            "INSERT INTO kbs (id, name, path, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (kb_id, row["name"], path, created_at, updated_at),
        )
        if path not in seen:
            seen.add(path)
            paths.append(path)
            conn.execute(
                "INSERT OR REPLACE INTO kb_paths"
                " (path, collection, status, files, chunks, last_error, progress,"
                "  last_indexed_at, created_at, updated_at)"
                " VALUES (?, ?, 'pending', 0, 0, '', '{}', '', ?, ?)",
                (path, qdrant.collection_name(path), created_at, ts),
            )
        legacy_collections.append(f"{qdrant.COLLECTION_PREFIX}{kb_id}")

    if has_legacy_files:
        conn.execute("DROP TABLE kb_files_legacy")
    for path in paths:
        # 旧 manifest 是按 kb_id 存的，新集合要从零索引：把该路径的 manifest 清掉
        conn.execute("DELETE FROM kb_files WHERE path = ?", (path,))
    conn.execute("DROP TABLE kbs_legacy")
    return {"migrated": len(legacy_kbs), "legacy_collections": legacy_collections, "paths": paths}


def _ensure_schema(conn: sqlite3.Connection) -> None:
    _migrate_legacy(conn)
    for statement in SCHEMA_STATEMENTS:
        conn.execute(statement)


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    """打开一条连接并确保表存在（必要时先把旧结构迁过来）。"""
    path = db_path()
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        _ensure_schema(conn)
        conn.commit()
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> str:
    """启动时调用：建表（幂等；旧结构顺带迁移），返回 sqlite 文件路径。"""
    with get_conn():
        pass
    return db_path()


def migrate_legacy() -> dict[str, Any]:
    """单独跑一次迁移并返回迁移信息（测试与运维用；重复调用第二次返回 migrated=0）。"""
    with get_conn() as conn:
        return _migrate_legacy(conn)


# ---------------------------------------------------------------- 行 → 字典


def _parse_progress(raw: Any) -> dict[str, Any]:
    try:
        value = json.loads(raw) if raw else {}
    except (TypeError, ValueError):
        value = {}
    return value if isinstance(value, dict) else {}


def _row_to_path_state(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "path": row["path"],
        "collection": row["collection"],
        "status": row["status"],
        "files": int(row["files"]),
        "chunks": int(row["chunks"]),
        "last_error": row["last_error"],
        "progress": _parse_progress(row["progress"]),
        "last_indexed_at": row["last_indexed_at"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


_KB_SELECT = (
    "SELECT k.id AS id, k.name AS name, k.path AS path,"
    " k.created_at AS kb_created_at, k.updated_at AS kb_updated_at,"
    " p.collection AS collection, p.status AS status, p.files AS files, p.chunks AS chunks,"
    " p.last_error AS last_error, p.progress AS progress, p.last_indexed_at AS last_indexed_at,"
    " p.created_at AS path_created_at, p.updated_at AS path_updated_at"
    " FROM kbs k LEFT JOIN kb_paths p ON p.path = k.path"
)


def _row_to_kb(row: sqlite3.Row) -> dict[str, Any]:
    """条目 + 该路径的同步状态合并成接口返回体。"""
    path = row["path"]
    return {
        "id": row["id"],
        "name": row["name"],
        "path": path,
        "collection": row["collection"] or qdrant.collection_name(path),
        "status": row["status"] or "pending",
        "files": int(row["files"] or 0),
        "chunks": int(row["chunks"] or 0),
        "last_error": row["last_error"] or "",
        "progress": _parse_progress(row["progress"]),
        "last_indexed_at": row["last_indexed_at"] or "",
        "created_at": row["kb_created_at"],
        "updated_at": row["path_updated_at"] or row["kb_updated_at"],
    }


# ---------------------------------------------------------------- 知识库条目（kbs）


def list_kbs() -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(_KB_SELECT + " ORDER BY k.id ASC").fetchall()
    return [_row_to_kb(r) for r in rows]


def get_kb(kb_id: int) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(_KB_SELECT + " WHERE k.id = ?", (int(kb_id),)).fetchone()
    return _row_to_kb(row) if row else None


def create_kb(name: str, path: str) -> dict[str, Any]:
    """建一条知识库条目；path 的状态行不存在时一并建（已存在则复用，即共享同一份向量数据）。"""
    ts = now_iso()
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO kb_paths"
            " (path, collection, status, files, chunks, last_error, progress,"
            "  last_indexed_at, created_at, updated_at)"
            " VALUES (?, ?, 'pending', 0, 0, '', '{}', '', ?, ?)"
            " ON CONFLICT(path) DO NOTHING",
            (path, qdrant.collection_name(path), ts, ts),
        )
        cur = conn.execute(
            "INSERT INTO kbs (name, path, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (name, path, ts, ts),
        )
        kb_id = int(cur.lastrowid)
    kb = get_kb(kb_id)
    assert kb is not None
    return kb


def update_kb(kb_id: int, **fields: Any) -> dict[str, Any] | None:
    """只改条目自身字段（目前只有 name）；同步状态在路径行上。"""
    unknown = set(fields) - set(UPDATABLE_KB_FIELDS)
    if unknown:
        raise ValueError(f"不可更新的字段: {sorted(unknown)}")
    if not fields:
        return get_kb(kb_id)
    assignments = [f"{key} = ?" for key in fields]
    values: list[Any] = list(fields.values())
    assignments.append("updated_at = ?")
    values.append(now_iso())
    values.append(int(kb_id))
    with get_conn() as conn:
        cur = conn.execute(f"UPDATE kbs SET {', '.join(assignments)} WHERE id = ?", values)
        if cur.rowcount == 0:
            return None
    return get_kb(kb_id)


def delete_kb(kb_id: int) -> dict[str, Any] | None:
    """删掉一条知识库条目，返回 {id, path, orphaned}。

    orphaned=True 表示这个 path 已经没有别的条目引用了，路径状态（kb_paths）与
    manifest（kb_files）一并清掉，调用方据此去删该路径的 Qdrant 集合；磁盘文件不动。
    """
    kb_id = int(kb_id)
    with get_conn() as conn:
        row = conn.execute("SELECT id, path FROM kbs WHERE id = ?", (kb_id,)).fetchone()
        if row is None:
            return None
        path = str(row["path"])
        conn.execute("DELETE FROM kbs WHERE id = ?", (kb_id,))
        remaining = conn.execute(
            "SELECT COUNT(*) AS n FROM kbs WHERE path = ?", (path,)
        ).fetchone()["n"]
        orphaned = int(remaining) == 0
        if orphaned:
            conn.execute("DELETE FROM kb_files WHERE path = ?", (path,))
            conn.execute("DELETE FROM kb_paths WHERE path = ?", (path,))
    return {"id": kb_id, "path": path, "orphaned": orphaned}


def count_kbs_for_path(path: str) -> int:
    with get_conn() as conn:
        row = conn.execute("SELECT COUNT(*) AS n FROM kbs WHERE path = ?", (path,)).fetchone()
    return int(row["n"])


def list_kb_refs(path: str) -> list[dict[str, Any]]:
    """引用该路径的知识库条目：[{id, name}]。"""
    with get_conn() as conn:
        rows = conn.execute("SELECT id, name FROM kbs WHERE path = ? ORDER BY id", (path,)).fetchall()
    return [{"id": int(row["id"]), "name": row["name"]} for row in rows]


def path_usage() -> dict[str, list[dict[str, Any]]]:
    """路径 → 引用它的知识库条目列表（供 /api/kb-paths 用）。"""
    usage: dict[str, list[dict[str, Any]]] = {}
    with get_conn() as conn:
        rows = conn.execute("SELECT id, name, path FROM kbs ORDER BY id").fetchall()
    for row in rows:
        usage.setdefault(str(row["path"]), []).append({"id": int(row["id"]), "name": row["name"]})
    return usage


# ---------------------------------------------------------------- 路径状态（kb_paths）


def get_path_state(path: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM kb_paths WHERE path = ?", (path,)).fetchone()
    return _row_to_path_state(row) if row else None


def list_path_states() -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM kb_paths ORDER BY path ASC").fetchall()
    return [_row_to_path_state(r) for r in rows]


def ensure_path_state(path: str) -> dict[str, Any]:
    """确保路径状态行存在（collection 由 path 决定），返回最新状态。"""
    ts = now_iso()
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO kb_paths"
            " (path, collection, status, files, chunks, last_error, progress,"
            "  last_indexed_at, created_at, updated_at)"
            " VALUES (?, ?, 'pending', 0, 0, '', '{}', '', ?, ?)"
            " ON CONFLICT(path) DO NOTHING",
            (path, qdrant.collection_name(path), ts, ts),
        )
    state = get_path_state(path)
    assert state is not None
    return state


def update_path_state(path: str, **fields: Any) -> dict[str, Any] | None:
    """更新路径状态（status/files/chunks/last_error/progress/last_indexed_at/collection）。"""
    unknown = set(fields) - set(UPDATABLE_PATH_FIELDS)
    if unknown:
        raise ValueError(f"不可更新的字段: {sorted(unknown)}")
    if "status" in fields and fields["status"] not in VALID_STATUSES:
        raise ValueError(f"非法状态: {fields['status']!r}")
    if not fields:
        return get_path_state(path)

    assignments: list[str] = []
    values: list[Any] = []
    for key, value in fields.items():
        if key == "progress":
            value = json.dumps(value if isinstance(value, dict) else {}, ensure_ascii=False)
        assignments.append(f"{key} = ?")
        values.append(value)
    assignments.append("updated_at = ?")
    values.append(now_iso())
    values.append(path)

    with get_conn() as conn:
        cur = conn.execute(
            f"UPDATE kb_paths SET {', '.join(assignments)} WHERE path = ?", values
        )
        if cur.rowcount == 0:
            return None
    return get_path_state(path)


def reset_path_for_resync(path: str) -> dict[str, Any] | None:
    """resync：该路径状态置 pending，清空上次的错误与进度（已索引的计数保留到下次刷新）。"""
    return update_path_state(path, status="pending", last_error="", progress={})


# ---------------------------------------------------------------- manifest（kb_files，按路径）


def get_manifest(path: str) -> dict[str, dict[str, Any]]:
    """该路径的 manifest：rel_path → {mtime, size, chunks, indexed_at}。"""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT rel_path, mtime, size, chunks, indexed_at FROM kb_files"
            " WHERE path = ? ORDER BY rel_path",
            (path,),
        ).fetchall()
    return {
        row["rel_path"]: {
            "mtime": float(row["mtime"]),
            "size": int(row["size"]),
            "chunks": int(row["chunks"]),
            "indexed_at": row["indexed_at"],
        }
        for row in rows
    }


def upsert_manifest_file(path: str, rel_path: str, mtime: float, size: int, chunks: int) -> None:
    """写入/更新一个文件的 manifest 行（mtime、size、chunks）。"""
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO kb_files (path, rel_path, mtime, size, chunks, indexed_at)"
            " VALUES (?, ?, ?, ?, ?, ?)"
            " ON CONFLICT(path, rel_path) DO UPDATE SET"
            " mtime = excluded.mtime, size = excluded.size, chunks = excluded.chunks,"
            " indexed_at = excluded.indexed_at",
            (path, rel_path, float(mtime), int(size), int(chunks), now_iso()),
        )


def delete_manifest_file(path: str, rel_path: str) -> None:
    with get_conn() as conn:
        conn.execute("DELETE FROM kb_files WHERE path = ? AND rel_path = ?", (path, rel_path))


def clear_manifest(path: str) -> None:
    with get_conn() as conn:
        conn.execute("DELETE FROM kb_files WHERE path = ?", (path,))
