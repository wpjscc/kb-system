"""manifest 增量判定单测 + sqlite kb_files 表读写（不联网）。"""

from __future__ import annotations

from app import db, manifest


def test_plan_sync_classifies_added_changed_unchanged_removed():
    stored = {
        "a.md": {"mtime": 100.0, "size": 10, "chunks": 1},
        "b.md": {"mtime": 200.0, "size": 20, "chunks": 2},
        "gone.md": {"mtime": 1.0, "size": 1, "chunks": 1},
    }
    current = {
        "a.md": {"mtime": 100.0, "size": 10},  # 没变
        "b.md": {"mtime": 201.0, "size": 20},  # mtime 变了
        "new.md": {"mtime": 5.0, "size": 5},  # 新增
    }

    plan = manifest.plan_sync(current, stored)
    assert plan.unchanged == ["a.md"]
    assert plan.changed == ["b.md"]
    assert plan.added == ["new.md"]
    assert plan.removed == ["gone.md"]
    assert plan.changed_count == 2  # 只有 added + changed 需要重嵌


def test_plan_sync_size_change_counts_as_changed():
    stored = {"a.md": {"mtime": 1.0, "size": 10}}
    current = {"a.md": {"mtime": 1.0, "size": 11}}
    plan = manifest.plan_sync(current, stored)
    assert plan.changed == ["a.md"]
    assert plan.unchanged == []


def test_plan_sync_ignores_sub_millisecond_mtime_noise():
    stored = {"a.md": {"mtime": 1.23456, "size": 10}}
    assert manifest.plan_sync({"a.md": {"mtime": 1.23456, "size": 10}}, stored).unchanged == ["a.md"]
    assert manifest.plan_sync({"a.md": {"mtime": 1.236, "size": 10}}, stored).changed == ["a.md"]


def test_plan_sync_first_run_everything_added():
    current = {"a.md": {"mtime": 1.0, "size": 3}, "b.pdf": {"mtime": 2.0, "size": 4}}
    plan = manifest.plan_sync(current, {})
    assert plan.added == ["a.md", "b.pdf"]
    assert plan.changed == [] and plan.unchanged == [] and plan.removed == []


def test_plan_sync_no_changes_means_no_embedding():
    stored = {"a.md": {"mtime": 100.0, "size": 10, "chunks": 3}}
    plan = manifest.plan_sync({"a.md": {"mtime": 100.0, "size": 10}}, stored)
    assert plan.changed_count == 0
    assert plan.unchanged == ["a.md"]
    assert plan.removed == []


def test_plan_sync_deleted_file_is_removed():
    stored = {"a.md": {"mtime": 100.0, "size": 10, "chunks": 1}}
    plan = manifest.plan_sync({}, stored)
    assert plan.removed == ["a.md"]
    assert plan.changed_count == 0


# ---------------------------------------------------------------- sqlite manifest


def test_manifest_table_roundtrip_and_delete(kb_root):
    db.init_db()
    kb = db.create_kb("demo", str(kb_root / "demo"))
    path = kb["path"]

    db.upsert_manifest_file(path, "a.md", 100.5, 12, 2)
    db.upsert_manifest_file(path, "sub/b.pdf", 200.5, 34, 1)
    stored = db.get_manifest(path)
    assert set(stored) == {"a.md", "sub/b.pdf"}
    assert stored["a.md"]["mtime"] == 100.5
    assert stored["a.md"]["size"] == 12
    assert stored["a.md"]["chunks"] == 2
    assert stored["a.md"]["indexed_at"]

    # 同一个 rel_path 再写是更新而不是新增
    db.upsert_manifest_file(path, "a.md", 101.5, 13, 3)
    stored = db.get_manifest(path)
    assert len(stored) == 2
    assert stored["a.md"]["size"] == 13 and stored["a.md"]["chunks"] == 3

    db.delete_manifest_file(path, "a.md")
    assert set(db.get_manifest(path)) == {"sub/b.pdf"}

    # 最后一个引用删掉时，该路径的 kb_files 行一并清掉
    result = db.delete_kb(kb["id"])
    assert result == {"id": kb["id"], "path": path, "orphaned": True}
    assert db.get_manifest(path) == {}


def test_manifest_is_shared_by_path(kb_root):
    """两个知识库指向同一路径：manifest 是同一份，删掉其中一个不清数据。"""
    db.init_db()
    path = str(kb_root / "demo")
    first = db.create_kb("a", path)
    second = db.create_kb("b", path)
    db.upsert_manifest_file(path, "a.md", 1.0, 2, 1)

    assert db.get_manifest(first["path"]) == db.get_manifest(second["path"])

    removed_one = db.delete_kb(first["id"])
    assert removed_one == {"id": first["id"], "path": path, "orphaned": False}
    assert set(db.get_manifest(path)) == {"a.md"}
    assert db.get_path_state(path) is not None

    removed_last = db.delete_kb(second["id"])
    assert removed_last["orphaned"] is True
    assert db.get_manifest(path) == {}
    assert db.get_path_state(path) is None
