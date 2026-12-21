"""上传接口单测：POST /api/kbs/{id}/upload（普通文件、.zip 自动解压、zip slip、损坏包、超限、
同名覆盖、404/400/413/500 中文错误、上传后状态回 pending）。"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest


def make_zip(entries: dict[str, bytes], dirs: list[str] | None = None) -> bytes:
    """把 {条目名: 内容} 打成 zip（目录项单独用 dirs 传，以 / 结尾）。"""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in dirs or []:
            archive.writestr(name if name.endswith("/") else name + "/", b"")
        for name, data in entries.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def upload(client, kb_id, files):
    return client.post(
        f"/api/kbs/{kb_id}/upload",
        files=[("files", item) for item in files],
    )


def make_kb(client, kb_root) -> dict:
    """建一个专用目录的知识库（不碰 conftest 里预置了 a.md 的 demo 目录）。"""
    resp = client.post("/api/kbs", json={"name": "上传测试"})
    assert resp.status_code == 201, resp.text
    kb = resp.json()
    assert kb["path"].startswith(str(kb_root) + "/")
    return kb


def kb_dir(kb) -> Path:
    return Path(kb["path"])


def assert_chinese(detail: str) -> None:
    assert any("\u4e00" <= ch <= "\u9fff" for ch in detail), f"原因应为中文: {detail}"


# ---------- 普通文件 ----------


def test_upload_md_writes_file_and_triggers_resync(client, kb_root):
    kb = make_kb(client, kb_root)
    resp = upload(client, kb["id"], [("note.md", b"# hello\nblueberry protocol\n", "text/markdown")])
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["ok"] is True
    assert body["kb_id"] == kb["id"]
    assert body["path"] == kb["path"]
    assert body["total"] == 1
    item = body["files"][0]
    assert item["name"] == "note.md"
    assert item["kind"] == "file"
    assert item["bytes"] == len(b"# hello\nblueberry protocol\n")
    assert item["saved_to"] == str(kb_dir(kb) / "note.md")
    assert item["overwritten"] is False

    saved = kb_dir(kb) / "note.md"
    assert saved.is_file()
    assert saved.read_bytes() == b"# hello\nblueberry protocol\n"

    # 上传不改 kb 的 path，并且状态回到 pending（等后台 worker 重扫）
    after = client.get(f"/api/kbs/{kb['id']}").json()
    assert after["path"] == kb["path"]
    assert after["status"] == "pending"
    assert body["status"] == "pending"


def test_upload_multiple_files(client, kb_root):
    kb = make_kb(client, kb_root)
    resp = upload(
        client,
        kb["id"],
        [
            ("a.md", b"aaa\n", "text/markdown"),
            ("b.txt", b"bbb\n", "text/plain"),
        ],
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["total"] == 2
    assert [item["name"] for item in body["files"]] == ["a.md", "b.txt"]
    assert (kb_dir(kb) / "a.md").read_text(encoding="utf-8") == "aaa\n"
    assert (kb_dir(kb) / "b.txt").read_text(encoding="utf-8") == "bbb\n"


def test_upload_only_basename_is_used(client, kb_root):
    kb = make_kb(client, kb_root)
    resp = upload(client, kb["id"], [("../../sub/dir/evil.md", b"x\n", "text/markdown")])
    assert resp.status_code == 200, resp.text
    item = resp.json()["files"][0]
    assert item["name"] == "evil.md"
    assert item["saved_to"] == str(kb_dir(kb) / "evil.md")
    assert (kb_dir(kb) / "evil.md").is_file()
    assert not (kb_root / "evil.md").exists()
    assert not (kb_root / "sub").exists()


def test_upload_illegal_chars_in_name_sanitized(client, kb_root):
    kb = make_kb(client, kb_root)
    resp = upload(client, kb["id"], [("a:b?c*.md", b"x\n", "text/markdown")])
    assert resp.status_code == 200, resp.text
    item = resp.json()["files"][0]
    assert item["name"] == "a-b-c-.md"
    assert (kb_dir(kb) / "a-b-c-.md").is_file()


def test_upload_same_name_twice_marks_overwritten(client, kb_root):
    kb = make_kb(client, kb_root)
    first = upload(client, kb["id"], [("dup.md", b"first\n", "text/markdown")])
    assert first.status_code == 200
    assert first.json()["files"][0]["overwritten"] is False

    second = upload(client, kb["id"], [("dup.md", b"second\n", "text/markdown")])
    assert second.status_code == 200
    item = second.json()["files"][0]
    assert item["overwritten"] is True
    assert (kb_dir(kb) / "dup.md").read_text(encoding="utf-8") == "second\n"


# ---------- .zip 自动解压 ----------


def test_upload_zip_extracts_relative_tree(client, kb_root):
    kb = make_kb(client, kb_root)
    archive = make_zip(
        {"sub/guide.md": b"# guide\nlink-9876\n", "report.docx": b"PK\x03\x04fake-docx"},
        dirs=["sub"],
    )
    resp = upload(client, kb["id"], [("normal.zip", archive, "application/zip")])
    assert resp.status_code == 200, resp.text
    item = resp.json()["files"][0]
    assert item["name"] == "normal.zip"
    assert item["kind"] == "zip"
    assert item["extracted"] == 2
    assert sorted(item["files"]) == ["report.docx", "sub/guide.md"]
    assert item["overwritten"] is False
    assert item["saved_to"] == str(kb_dir(kb))

    assert (kb_dir(kb) / "sub" / "guide.md").read_bytes() == b"# guide\nlink-9876\n"
    assert (kb_dir(kb) / "report.docx").is_file()
    # zip 包本身不留在目录里（只留解压出来的文件）
    assert not (kb_dir(kb) / "normal.zip").exists()


def test_upload_zip_twice_marks_overwritten(client, kb_root):
    kb = make_kb(client, kb_root)
    archive = make_zip({"sub/guide.md": b"v1\n"})
    first = upload(client, kb["id"], [("again.zip", archive, "application/zip")])
    assert first.json()["files"][0]["overwritten"] is False

    second = upload(client, kb["id"], [("again.zip", archive, "application/zip")])
    item = second.json()["files"][0]
    assert item["overwritten"] is True
    assert item["extracted"] == 1


def test_upload_zip_dir_entries_are_skipped(client, kb_root):
    kb = make_kb(client, kb_root)
    archive = make_zip({"sub/only.md": b"hi\n"}, dirs=["sub", "empty-dir"])
    resp = upload(client, kb["id"], [("dirs.zip", archive, "application/zip")])
    assert resp.status_code == 200, resp.text
    item = resp.json()["files"][0]
    assert item["extracted"] == 1
    assert item["files"] == ["sub/only.md"]
    assert not (kb_dir(kb) / "empty-dir").exists()


# ---------- zip slip 与路径守卫 ----------


def test_zip_slip_rejected_and_nothing_written(client, tmp_path, kb_root):
    kb = make_kb(client, kb_root)
    archive = make_zip({"../evil.txt": b"pwned\n", "ok.md": b"fine\n"})
    resp = upload(client, kb["id"], [("evil.zip", archive, "application/zip")])
    assert resp.status_code == 400, resp.text
    detail = resp.json()["detail"]
    assert_chinese(detail)
    assert "evil.txt" in detail
    assert ".." in detail

    # 整包拒绝：合法条目也不写
    assert not (kb_dir(kb) / "ok.md").exists()
    assert not (kb_root / "evil.txt").exists()
    assert not (tmp_path / "evil.txt").exists()


def test_zip_absolute_entry_rejected(client, tmp_path, kb_root):
    kb = make_kb(client, kb_root)
    target = str(tmp_path / "abs-evil.txt")
    archive = make_zip({target: b"pwned\n"})
    resp = upload(client, kb["id"], [("abs.zip", archive, "application/zip")])
    assert resp.status_code == 400, resp.text
    detail = resp.json()["detail"]
    assert_chinese(detail)
    assert "abs-evil.txt" in detail
    assert not Path(target).exists()


def test_zip_entry_through_symlink_dir_rejected(client, tmp_path, kb_root):
    """知识库目录里有个指向外部的符号链接目录；zip 条目想写进去时必须被拒。"""
    outside = tmp_path / "outside-dir"
    outside.mkdir()
    kb = make_kb(client, kb_root)
    (kb_dir(kb) / "escape").symlink_to(outside)

    archive = make_zip({"escape/evil.txt": b"pwned\n"})
    resp = upload(client, kb["id"], [("sym.zip", archive, "application/zip")])
    assert resp.status_code == 400, resp.text
    assert_chinese(resp.json()["detail"])
    assert not (outside / "evil.txt").exists()


def test_zip_symlink_file_entry_rejected(client, tmp_path, kb_root):
    outside = tmp_path / "outside-file.txt"
    outside.write_text("orig\n", encoding="utf-8")
    kb = make_kb(client, kb_root)
    (kb_dir(kb) / "link.md").symlink_to(outside)

    archive = make_zip({"link.md": b"pwned\n"})
    resp = upload(client, kb["id"], [("symfile.zip", archive, "application/zip")])
    assert resp.status_code == 400, resp.text
    assert_chinese(resp.json()["detail"])
    assert outside.read_text(encoding="utf-8") == "orig\n"


# ---------- 损坏包与超限 ----------


def test_broken_zip_returns_400_chinese(client, kb_root):
    kb = make_kb(client, kb_root)
    good = make_zip({"a.md": b"hello\n"})
    truncated = good[: len(good) // 2]
    resp = upload(client, kb["id"], [("broken.zip", truncated, "application/zip")])
    assert resp.status_code == 400, resp.text
    detail = resp.json()["detail"]
    assert_chinese(detail)
    assert "zip" in detail
    assert not (kb_dir(kb) / "a.md").exists()


def test_not_a_zip_with_zip_extension_returns_400(client, kb_root):
    kb = make_kb(client, kb_root)
    resp = upload(client, kb["id"], [("fake.zip", b"this is plain text\n", "application/zip")])
    assert resp.status_code == 400, resp.text
    assert_chinese(resp.json()["detail"])


def test_upload_over_max_bytes_returns_413_and_not_written(client, kb_root, monkeypatch):
    monkeypatch.setenv("UPLOAD_MAX_BYTES", "16")
    kb = make_kb(client, kb_root)
    resp = upload(client, kb["id"], [("big.md", b"x" * 64, "text/markdown")])
    assert resp.status_code == 413, resp.text
    detail = resp.json()["detail"]
    assert_chinese(detail)
    assert "UPLOAD_MAX_BYTES" in detail
    assert not (kb_dir(kb) / "big.md").exists()
    # 失败不触发状态改动：路径仍是 pending 的初始状态，files 仍为 0
    assert client.get(f"/api/kbs/{kb['id']}").json()["files"] == 0


def test_unzip_max_files_limit_returns_413_and_nothing_written(client, kb_root, monkeypatch):
    monkeypatch.setenv("UNZIP_MAX_FILES", "2")
    kb = make_kb(client, kb_root)
    archive = make_zip({"a.md": b"a\n", "b.md": b"b\n", "c.md": b"c\n"})
    resp = upload(client, kb["id"], [("many.zip", archive, "application/zip")])
    assert resp.status_code == 413, resp.text
    detail = resp.json()["detail"]
    assert_chinese(detail)
    assert "UNZIP_MAX_FILES" in detail
    for name in ("a.md", "b.md", "c.md"):
        assert not (kb_dir(kb) / name).exists()


def test_unzip_max_bytes_limit_returns_413_and_nothing_written(client, kb_root, monkeypatch):
    monkeypatch.setenv("UNZIP_MAX_BYTES", "32")
    kb = make_kb(client, kb_root)
    archive = make_zip({"a.md": b"a" * 20, "b.md": b"b" * 20})
    resp = upload(client, kb["id"], [("bigzip.zip", archive, "application/zip")])
    assert resp.status_code == 413, resp.text
    detail = resp.json()["detail"]
    assert_chinese(detail)
    assert "UNZIP_MAX_BYTES" in detail
    assert not (kb_dir(kb) / "a.md").exists()
    assert not (kb_dir(kb) / "b.md").exists()


def test_write_failure_returns_500_chinese(client, kb_root, monkeypatch):
    from app import uploads as kbuploads

    def boom(dest, data):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(kbuploads, "_write_bytes", boom)
    kb = make_kb(client, kb_root)
    resp = upload(client, kb["id"], [("note.md", b"hi\n", "text/markdown")])
    assert resp.status_code == 500, resp.text
    detail = resp.json()["detail"]
    assert_chinese(detail)
    assert "note.md" in detail
    assert not (kb_dir(kb) / "note.md").exists()


# ---------- 边界：404 / 空上传 ----------


def test_upload_to_missing_kb_returns_404(client):
    resp = upload(client, 999999, [("note.md", b"hi\n", "text/markdown")])
    assert resp.status_code == 404
    assert_chinese(resp.json()["detail"])


def test_upload_without_files_returns_400_chinese(client, kb_root):
    kb = make_kb(client, kb_root)
    # 完全不带 multipart 内容
    resp = client.post(f"/api/kbs/{kb['id']}/upload")
    assert resp.status_code == 400, resp.text
    assert_chinese(resp.json()["detail"])

    # 字段名写错（不是 files）也算没收到文件
    resp = client.post(
        f"/api/kbs/{kb['id']}/upload",
        files=[("wrongfield", ("note.md", b"hi\n", "text/markdown"))],
    )
    assert resp.status_code == 400, resp.text
    assert_chinese(resp.json()["detail"])
    assert not (kb_dir(kb) / "note.md").exists()


def test_upload_into_kb_root_itself_rejected(client, kb_root):
    """即使 kb 记录里的 path 被改成 /kb 本身，上传也要被路径守卫挡住。"""
    from app import db

    kb = make_kb(client, kb_root)
    with db.get_conn() as conn:
        conn.execute("UPDATE kbs SET path = ? WHERE id = ?", (str(kb_root), kb["id"]))
    resp = upload(client, kb["id"], [("note.md", b"hi\n", "text/markdown")])
    assert resp.status_code == 400, resp.text
    assert_chinese(resp.json()["detail"])
    assert not (kb_root / "note.md").exists()


@pytest.mark.parametrize("raw, expected", [
    ("note.md", "note.md"),
    ("../../etc/passwd", "passwd"),
    ("dir\\sub\\note.md", "note.md"),
    ("a:b?c*.md", "a-b-c-.md"),
    ("  空白名.md  ", "空白名.md"),
])
def test_sanitize_filename_cases(raw, expected):
    from app.uploads import sanitize_filename

    assert sanitize_filename(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", "/", "..", "."])
def test_sanitize_filename_rejects_empty(raw):
    from app.uploads import UploadError, sanitize_filename

    with pytest.raises(UploadError) as excinfo:
        sanitize_filename(raw)
    assert excinfo.value.status_code == 400
