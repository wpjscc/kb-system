"""文档浏览接口单测：GET /api/kbs/{id}/files、GET /api/kbs/{id}/file、GET /api/kbs/{id}/file/raw、
DELETE /api/kbs/{id}/file，以及 docbrowse 的路径守卫、预览分块（与索引一致）和原文件响应头。"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from app import db, docbrowse, indexer, parsers, qdrant
from tests.test_parsers import make_docx, make_pdf

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00\x01\x02\x03" * 8


# ---------------------------------------------------------------- 辅助


def make_kb(client, name: str = "浏览测试") -> dict[str, Any]:
    resp = client.post("/api/kbs", json={"name": name})
    assert resp.status_code == 201, resp.text
    return resp.json()


def kb_dir(kb: dict[str, Any]) -> Path:
    return Path(kb["path"])


def write(path: Path, data: bytes | str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        path.write_text(data, encoding="utf-8")
    else:
        path.write_bytes(data)
    return path


def mark_indexed(kb: dict[str, Any], rel_path: str, chunks: int) -> None:
    """模拟索引完成后 manifest 里的一行（mtime/size 取磁盘上的真实值）。"""
    st = (kb_dir(kb) / rel_path).stat()
    db.upsert_manifest_file(kb["path"], rel_path, st.st_mtime, st.st_size, chunks)


def assert_chinese(detail: str) -> None:
    assert any("\u4e00" <= ch <= "\u9fff" for ch in detail), f"原因应为中文: {detail}"


# ---------------------------------------------------------------- GET /files


def test_files_lists_nested_supported_and_unsupported(client, kb_root):
    kb = make_kb(client)
    write(kb_dir(kb) / "a.md", "# A\n")
    write(kb_dir(kb) / "sub" / "guide.md", "# guide\n")
    write(kb_dir(kb) / "sub" / "deep" / "tool.py", "print(1)\n")
    write(kb_dir(kb) / "image.png", PNG_BYTES)
    # 隐藏文件 / 隐藏目录 / 排除目录 / 锁文件都不该出现
    write(kb_dir(kb) / ".hidden.md", "hidden\n")
    write(kb_dir(kb) / ".git" / "config", "x\n")
    write(kb_dir(kb) / "node_modules" / "pkg" / "x.md", "x\n")
    write(kb_dir(kb) / "package-lock.json", "{}\n")
    mark_indexed(kb, "a.md", 2)
    mark_indexed(kb, "sub/guide.md", 1)

    resp = client.get(f"/api/kbs/{kb['id']}/files")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["kb_id"] == kb["id"]
    assert body["path"] == kb["path"]
    assert body["total"] == 4
    assert [item["rel_path"] for item in body["items"]] == [
        "a.md",
        "image.png",
        "sub/deep/tool.py",
        "sub/guide.md",
    ]

    by_rel = {item["rel_path"]: item for item in body["items"]}
    a = by_rel["a.md"]
    assert a["name"] == "a.md"
    assert a["size"] == len("# A\n".encode())
    assert a["mtime"] > 0
    assert a["supported"] is True
    assert a["indexed"] is True
    assert a["chunks"] == 2
    assert "skipped_reason" not in a

    guide = by_rel["sub/guide.md"]
    assert guide["name"] == "guide.md"
    assert guide["supported"] is True and guide["indexed"] is True and guide["chunks"] == 1

    tool = by_rel["sub/deep/tool.py"]
    assert tool["name"] == "tool.py"
    assert tool["supported"] is True and tool["indexed"] is False and tool["chunks"] == 0

    png = by_rel["image.png"]
    assert png["supported"] is False and png["indexed"] is False and png["chunks"] == 0
    assert png["skipped_reason"] == "该文件类型不参与索引"


def test_files_flags_empty_and_oversize(client, kb_root, monkeypatch):
    kb = make_kb(client)
    write(kb_dir(kb) / "empty.md", b"")
    write(kb_dir(kb) / "big.md", "x" * 100)
    monkeypatch.setenv("MAX_FILE_BYTES", "16")

    items = {item["rel_path"]: item for item in client.get(f"/api/kbs/{kb['id']}/files").json()["items"]}
    assert items["empty.md"]["skipped_reason"] == "文件为空，不参与索引"
    assert items["big.md"]["supported"] is True
    assert "大小上限" in items["big.md"]["skipped_reason"]
    assert items["big.md"]["indexed"] is False


def test_files_empty_dir_and_missing_kb(client, kb_root):
    kb = make_kb(client)
    body = client.get(f"/api/kbs/{kb['id']}/files").json()
    assert body["items"] == [] and body["total"] == 0
    assert client.get("/api/kbs/999/files").status_code == 404


def test_doc_endpoints_404_for_missing_kb(client):
    assert client.get("/api/kbs/999/file", params={"path": "a.md"}).status_code == 404
    assert client.get("/api/kbs/999/file/raw", params={"path": "a.md"}).status_code == 404
    assert client.delete("/api/kbs/999/file", params={"path": "a.md"}).status_code == 404


# ---------------------------------------------------------------- GET /file 预览


def test_file_preview_markdown_matches_index_chunks(client, kb_root):
    kb = make_kb(client)
    content = "# 蓝莓协议\n\n- 第一条\n- 第二条\n\n## 附录\n末尾一行\n"
    write(kb_dir(kb) / "doc.md", content)
    mark_indexed(kb, "doc.md", 1)

    resp = client.get(f"/api/kbs/{kb['id']}/file", params={"path": "doc.md"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["kb_id"] == kb["id"]
    assert body["file"] == "doc.md" and body["name"] == "doc.md"
    assert body["size"] == len(content.encode())
    assert isinstance(body["mtime"], float)
    assert body["supported"] is True
    assert body["indexed"] is True
    assert body["indexed_chunks"] == 1
    assert body["kind"] == "markdown"
    assert body["content"] == content
    assert body["truncated"] is False
    assert body["line_count"] == 7
    assert body["chunk_count"] == 1
    chunk = body["chunks"][0]
    assert chunk["index"] == 0
    assert chunk["line_start"] == 1 and chunk["line_end"] == 7
    assert chunk["content"] == content.rstrip("\n")

    # 与索引切块完全一致（同一套 parsers.to_chunks）
    expected = parsers.to_chunks(
        parsers.ParsedFile(file="doc.md", kind="text", segments=[parsers.Segment(text=content)])
    )
    assert [c["content"] for c in body["chunks"]] == [c.content for c in expected]
    assert [(c["line_start"], c["line_end"]) for c in body["chunks"]] == [
        (c.line_start, c.line_end) for c in expected
    ]


def test_file_preview_long_text_has_multiple_chunks(client, kb_root):
    kb = make_kb(client)
    content = "\n".join(f"第{n}行 " + "x" * 50 for n in range(1, 41)) + "\n"
    write(kb_dir(kb) / "long.txt", content)

    body = client.get(f"/api/kbs/{kb['id']}/file", params={"path": "long.txt"}).json()
    assert body["kind"] == "text"
    assert body["content"] == content
    assert body["line_count"] == 40
    assert body["chunk_count"] == len(body["chunks"]) >= 2
    assert [c["index"] for c in body["chunks"]] == list(range(len(body["chunks"])))
    assert body["chunks"][0]["line_start"] == 1
    assert body["chunks"][-1]["line_end"] == 40
    for prev, nxt in zip(body["chunks"], body["chunks"][1:]):
        assert nxt["line_start"] <= prev["line_end"] + 1

    expected = parsers.to_chunks(
        parsers.ParsedFile(file="long.txt", kind="text", segments=[parsers.Segment(text=content)])
    )
    assert [c["content"] for c in body["chunks"]] == [c.content for c in expected]
    assert [(c["line_start"], c["line_end"]) for c in body["chunks"]] == [
        (c.line_start, c.line_end) for c in expected
    ]


def test_file_preview_code_kind_and_nested_path(client, kb_root):
    kb = make_kb(client)
    write(kb_dir(kb) / "sub" / "tool.py", "print(1)\n")
    body = client.get(f"/api/kbs/{kb['id']}/file", params={"path": "sub/tool.py"}).json()
    assert body["kind"] == "code"
    assert body["file"] == "sub/tool.py" and body["name"] == "tool.py"
    assert body["content"] == "print(1)\n"
    assert body["indexed"] is False and body["indexed_chunks"] == 0
    assert body["chunk_count"] == 1


def test_file_preview_pdf_pages_and_chunks(client, kb_root):
    kb = make_kb(client)
    write(kb_dir(kb) / "report.pdf", make_pdf([["first page blueberry"], ["page two appendix"]]))
    mark_indexed(kb, "report.pdf", 2)

    body = client.get(f"/api/kbs/{kb['id']}/file", params={"path": "report.pdf"}).json()
    assert body["kind"] == "pdf"
    assert body["page_count"] == 2
    assert [page["page"] for page in body["pages"]] == [1, 2]
    assert "first page blueberry" in body["pages"][0]["text"]
    assert "page two appendix" in body["pages"][1]["text"]
    assert body["indexed"] is True and body["indexed_chunks"] == 2
    assert body["chunk_count"] == 2 == len(body["chunks"])
    assert [chunk["page"] for chunk in body["chunks"]] == [1, 2]
    assert [chunk["index"] for chunk in body["chunks"]] == [0, 1]
    assert all("line_start" not in chunk for chunk in body["chunks"])
    assert "content" not in body  # pdf 只给按页文本


def test_file_preview_docx_paragraphs_and_chunks(client, kb_root):
    kb = make_kb(client)
    write(
        kb_dir(kb) / "sup.docx",
        make_docx(["蓝莓协议补充条款", "", "第二条：仅限内部使用。"]),
    )
    mark_indexed(kb, "sup.docx", 1)

    body = client.get(f"/api/kbs/{kb['id']}/file", params={"path": "sup.docx"}).json()
    assert body["kind"] == "docx"
    assert body["paragraphs"] == [
        {"index": 1, "text": "蓝莓协议补充条款"},
        {"index": 3, "text": "第二条：仅限内部使用。"},
    ]
    assert body["paragraph_count"] == 2
    chunk = body["chunks"][0]
    assert chunk["index"] == 0
    assert chunk["para_start"] == 1 and chunk["para_end"] == 3
    assert "蓝莓协议补充条款" in chunk["content"]
    assert all("line_start" not in c for c in body["chunks"])


def test_file_preview_unsupported_png(client, kb_root):
    kb = make_kb(client)
    write(kb_dir(kb) / "pic.png", PNG_BYTES)

    body = client.get(f"/api/kbs/{kb['id']}/file", params={"path": "pic.png"}).json()
    assert body["kind"] == "unsupported"
    assert body["reason"] == "该文件类型不参与索引"
    assert body["size"] == len(PNG_BYTES)
    assert body["supported"] is False and body["indexed"] is False
    assert body["chunks"] == [] and body["chunk_count"] == 0
    assert "content" not in body and "pages" not in body


def test_file_preview_binary_text_file_is_unsupported(client, kb_root):
    kb = make_kb(client)
    write(kb_dir(kb) / "bin.txt", b"abc\x00def\x00")
    body = client.get(f"/api/kbs/{kb['id']}/file", params={"path": "bin.txt"}).json()
    assert body["kind"] == "unsupported"
    assert "二进制" in body["reason"]


def test_file_preview_broken_pdf_is_unsupported(client, kb_root):
    kb = make_kb(client)
    write(kb_dir(kb) / "bad.pdf", b"not a pdf at all")
    resp = client.get(f"/api/kbs/{kb['id']}/file", params={"path": "bad.pdf"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["kind"] == "unsupported"
    assert assert_chinese(body["reason"]) is None


def test_file_preview_truncates_large_text(client, kb_root, monkeypatch):
    kb = make_kb(client)
    content = "0123456789\n" * 40  # 440 字节
    write(kb_dir(kb) / "big.md", content)
    monkeypatch.setenv("PREVIEW_MAX_BYTES", "64")

    body = client.get(f"/api/kbs/{kb['id']}/file", params={"path": "big.md"}).json()
    assert body["truncated"] is True
    assert body["size"] == len(content)
    assert len(body["content"]) <= 64
    assert content.startswith(body["content"])
    assert body["chunk_count"] == len(body["chunks"]) >= 1


@pytest.mark.parametrize("limit,expected_chars", [(100, 33), (99, 33), (98, 32)])
def test_file_preview_truncates_chinese_text_without_mojibake(
    client, kb_root, monkeypatch, limit, expected_chars
):
    """截断点落在 UTF-8 多字节字符中间时不能回退 gb18030，把整篇中文解成乱码。

    内容 360 字节（120 个汉字）；limit=100 落在第 34 个字中间（100 = 33×3 + 1），
    limit=99 正好在字的边界，limit=98 落在第 33 个字中间。
    """
    kb = make_kb(client)
    content = "蓝莓协议中文测试内容" * 12
    assert len(content) == 120 and len(content.encode("utf-8")) == 360
    write(kb_dir(kb) / "cn.md", content)
    monkeypatch.setenv("PREVIEW_MAX_BYTES", str(limit))

    body = client.get(f"/api/kbs/{kb['id']}/file", params={"path": "cn.md"}).json()
    assert body["truncated"] is True
    assert body["size"] == 360
    text = body["content"]
    assert len(text) == expected_chars
    # 只能是原文的前缀：乱码（gb18030 回退）会直接让这个断言挂掉
    assert content.startswith(text)
    # 没有替换符，也没有 UTF-8 字节被当成 gb18030 后落进私用区的字符
    assert "\ufffd" not in text
    assert not any(0xE000 <= ord(ch) <= 0xF8FF for ch in text)
    assert all("\u4e00" <= ch <= "\u9fff" for ch in text)
    assert body["line_count"] == 1
    assert body["chunks"][0]["content"] == text


def test_file_preview_small_text_not_truncated(client, kb_root):
    kb = make_kb(client)
    write(kb_dir(kb) / "small.md", "短文本\n")
    body = client.get(f"/api/kbs/{kb['id']}/file", params={"path": "small.md"}).json()
    assert body["truncated"] is False
    assert body["content"] == "短文本\n"


def test_file_preview_truncates_pdf_text(client, kb_root, monkeypatch):
    kb = make_kb(client)
    write(kb_dir(kb) / "r.pdf", make_pdf([["aaaa first page text"], ["bbbb second page text"]]))
    monkeypatch.setenv("PREVIEW_MAX_BYTES", "20")

    body = client.get(f"/api/kbs/{kb['id']}/file", params={"path": "r.pdf"}).json()
    assert body["truncated"] is True
    assert len(body["pages"]) == 1
    assert len(body["pages"][0]["text"]) <= 20


@pytest.mark.parametrize(
    "bad",
    ["../etc/passwd", "/etc/passwd", "sub/../../a.md", "..", ".", "", "a\\..\\b.md"],
)
def test_file_preview_rejects_bad_paths(client, kb_root, bad):
    kb = make_kb(client)
    write(kb_dir(kb) / "a.md", "hello\n")
    resp = client.get(f"/api/kbs/{kb['id']}/file", params={"path": bad})
    assert resp.status_code == 400, (bad, resp.status_code, resp.text)
    assert_chinese(resp.json()["detail"])


def test_file_preview_rejects_directory(client, kb_root):
    kb = make_kb(client)
    write(kb_dir(kb) / "sub" / "a.md", "hello\n")
    resp = client.get(f"/api/kbs/{kb['id']}/file", params={"path": "sub"})
    assert resp.status_code == 400
    assert "目录" in resp.json()["detail"]


def test_file_preview_rejects_symlink_outside_kb(client, kb_root, tmp_path):
    kb = make_kb(client)
    outside = write(tmp_path / "outside" / "secret.md", "secret\n")
    (kb_dir(kb) / "escape.md").symlink_to(outside)
    resp = client.get(f"/api/kbs/{kb['id']}/file", params={"path": "escape.md"})
    assert resp.status_code == 400
    assert "符号链接" in resp.json()["detail"]


def test_file_preview_missing_file_returns_404(client, kb_root):
    kb = make_kb(client)
    resp = client.get(f"/api/kbs/{kb['id']}/file", params={"path": "nope.md"})
    assert resp.status_code == 404
    assert "文件不存在" in resp.json()["detail"]
    assert client.get(f"/api/kbs/{kb['id']}/file", params={"path": "sub/nope.md"}).status_code == 404


# ---------------------------------------------------------------- GET /file/raw


@pytest.mark.parametrize(
    "name,content,expected_type",
    [
        ("doc.md", b"# hi\n", "text/markdown; charset=utf-8"),
        ("note.txt", b"hello\n", "text/plain; charset=utf-8"),
        ("code.py", b"print(1)\n", "text/plain; charset=utf-8"),
        ("pic.png", PNG_BYTES, "application/octet-stream"),
    ],
)
def test_file_raw_content_type_and_bytes(client, kb_root, name, content, expected_type):
    kb = make_kb(client)
    write(kb_dir(kb) / name, content)
    resp = client.get(f"/api/kbs/{kb['id']}/file/raw", params={"path": name})
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"] == expected_type
    assert resp.headers["content-disposition"].startswith("inline")
    assert resp.content == content


def test_file_raw_pdf_and_docx_content_types(client, kb_root):
    kb = make_kb(client)
    pdf = make_pdf([["raw pdf page"]])
    docx_bytes = make_docx(["原始 docx 段落"])
    write(kb_dir(kb) / "r.pdf", pdf)
    write(kb_dir(kb) / "d.docx", docx_bytes)

    pdf_resp = client.get(f"/api/kbs/{kb['id']}/file/raw", params={"path": "r.pdf"})
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert pdf_resp.content == pdf

    docx_resp = client.get(f"/api/kbs/{kb['id']}/file/raw", params={"path": "d.docx"})
    assert docx_resp.status_code == 200
    assert docx_resp.headers["content-type"] == (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )
    assert docx_resp.content == docx_bytes


def test_file_raw_head_has_headers(client, kb_root):
    kb = make_kb(client)
    write(kb_dir(kb) / "r.pdf", make_pdf([["head check"]]))
    resp = client.head(f"/api/kbs/{kb['id']}/file/raw", params={"path": "r.pdf"})
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/pdf"
    assert resp.headers["content-disposition"].startswith("inline")


def test_file_raw_guards_and_404(client, kb_root):
    kb = make_kb(client)
    write(kb_dir(kb) / "a.md", "hello\n")
    for bad in ("../x.md", "/etc/passwd", "sub/../../a.md"):
        resp = client.get(f"/api/kbs/{kb['id']}/file/raw", params={"path": bad})
        assert resp.status_code == 400, (bad, resp.status_code, resp.text)
        assert_chinese(resp.json()["detail"])
    assert client.get(f"/api/kbs/{kb['id']}/file/raw", params={"path": "nope.md"}).status_code == 404


def test_content_type_and_inline_disposition_helpers():
    assert docbrowse.content_type_for("a.PDF") == "application/pdf"
    assert docbrowse.content_type_for("a.md") == "text/markdown; charset=utf-8"
    assert docbrowse.content_type_for("a.docx").startswith("application/vnd.openxmlformats")
    assert docbrowse.content_type_for("a.py") == "text/plain; charset=utf-8"
    assert docbrowse.content_type_for("a.bin") == "application/octet-stream"
    disposition = docbrowse.inline_disposition("蓝莓 report.pdf")
    assert disposition.startswith("inline;")
    assert "filename*=UTF-8''" in disposition


# ---------------------------------------------------------------- DELETE /file


def ready_kb_with_two_files(client) -> dict[str, Any]:
    kb = make_kb(client)
    write(kb_dir(kb) / "one.md", "# one\nblueberry\n")
    write(kb_dir(kb) / "sub" / "two.md", "# two\n")
    mark_indexed(kb, "one.md", 1)
    mark_indexed(kb, "sub/two.md", 1)
    db.update_path_state(kb["path"], status="ready", files=2, chunks=2)
    return kb


def test_delete_file_removes_file_and_marks_pending(client, kb_root):
    kb = ready_kb_with_two_files(client)

    resp = client.delete(f"/api/kbs/{kb['id']}/file", params={"path": "one.md"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["ok"] is True
    assert body["kb_id"] == kb["id"]
    assert body["file"] == "one.md"
    assert body["path"] == str(kb_dir(kb) / "one.md")
    assert body["resync"] is False  # 单测里 INDEXER_ENABLED=0
    assert body["status"] == "pending"

    assert not (kb_dir(kb) / "one.md").exists()
    assert (kb_dir(kb) / "sub" / "two.md").is_file()
    assert kb_dir(kb).is_dir()
    assert client.get(f"/api/kbs/{kb['id']}").json()["status"] == "pending"
    # manifest 行留给后台 worker 按 plan.removed 清（它据此删 Qdrant 里的点）
    assert set(db.get_manifest(kb["path"])) == {"one.md", "sub/two.md"}


def test_delete_nested_file(client, kb_root):
    kb = ready_kb_with_two_files(client)
    resp = client.delete(f"/api/kbs/{kb['id']}/file", params={"path": "sub/two.md"})
    assert resp.status_code == 200, resp.text
    assert resp.json()["file"] == "sub/two.md"
    assert not (kb_dir(kb) / "sub" / "two.md").exists()
    assert (kb_dir(kb) / "one.md").is_file()


def test_delete_file_enqueues_resync_when_indexer_enabled(client, kb_root, monkeypatch):
    from app import main as app_main

    kb = ready_kb_with_two_files(client)
    queued: list[str] = []

    class FakeIndexer:
        def enqueue(self, path: str) -> None:
            queued.append(path)

    monkeypatch.setenv("INDEXER_ENABLED", "1")
    monkeypatch.setattr(app_main, "get_indexer", lambda: FakeIndexer())

    resp = client.delete(f"/api/kbs/{kb['id']}/file", params={"path": "one.md"})
    assert resp.status_code == 200, resp.text
    assert resp.json()["resync"] is True
    assert queued == [kb["path"]]


def test_delete_then_resync_drops_manifest_row_and_qdrant_points(client, kb_root, monkeypatch):
    """删文件后跑一次按路径同步：该文件的点按 file 删掉、manifest 行移除，另一个文件保留。"""
    kb = ready_kb_with_two_files(client)
    deleted_from_qdrant: list[str] = []

    async def fake_ensure_collection(client_, name, dim=768):
        return None

    async def fake_delete_by_file(client_, name, rel_path):
        deleted_from_qdrant.append(rel_path)

    async def fake_upsert_points(client_, name, points):
        return len(points)

    async def fake_count_points(client_, name):
        return 1

    async def fake_rebuild_collection(client_, name, dim=768):
        return 1

    monkeypatch.setattr(qdrant, "ensure_collection", fake_ensure_collection)
    monkeypatch.setattr(qdrant, "delete_by_file", fake_delete_by_file)
    monkeypatch.setattr(qdrant, "upsert_points", fake_upsert_points)
    monkeypatch.setattr(qdrant, "count_points", fake_count_points)
    monkeypatch.setattr(qdrant, "rebuild_collection", fake_rebuild_collection)

    resp = client.delete(f"/api/kbs/{kb['id']}/file", params={"path": "one.md"})
    assert resp.status_code == 200, resp.text

    summary = asyncio.run(indexer.get_indexer().sync_path(kb["path"]))
    assert summary["status"] == "ready"
    assert "one.md" in deleted_from_qdrant
    assert set(db.get_manifest(kb["path"])) == {"sub/two.md"}
    state = db.get_path_state(kb["path"])
    assert state is not None
    assert state["status"] == "ready" and state["files"] == 1
    # files 接口同步反映：只剩 sub/two.md 还在 indexed
    items = {
        item["rel_path"]: item
        for item in client.get(f"/api/kbs/{kb['id']}/files").json()["items"]
    }
    assert set(items) == {"sub/two.md"}
    assert items["sub/two.md"]["indexed"] is True


@pytest.mark.parametrize("bad", ["../x.md", "/etc/passwd", "", ".", "sub/../../x.md"])
def test_delete_rejects_bad_paths(client, kb_root, bad):
    kb = make_kb(client)
    write(kb_dir(kb) / "a.md", "x\n")
    resp = client.delete(f"/api/kbs/{kb['id']}/file", params={"path": bad})
    assert resp.status_code == 400, (bad, resp.status_code, resp.text)
    assert_chinese(resp.json()["detail"])
    assert (kb_dir(kb) / "a.md").is_file()


def test_delete_rejects_directory_and_kb_root(client, kb_root):
    kb = make_kb(client)
    write(kb_dir(kb) / "sub" / "a.md", "x\n")

    resp = client.delete(f"/api/kbs/{kb['id']}/file", params={"path": "sub"})
    assert resp.status_code == 400
    assert "目录" in resp.json()["detail"]
    assert (kb_dir(kb) / "sub" / "a.md").is_file()

    root_resp = client.delete(f"/api/kbs/{kb['id']}/file", params={"path": "."})
    assert root_resp.status_code == 400
    assert kb_dir(kb).is_dir()


def test_delete_missing_file_returns_404(client, kb_root):
    kb = make_kb(client)
    write(kb_dir(kb) / "a.md", "x\n")
    resp = client.delete(f"/api/kbs/{kb['id']}/file", params={"path": "nope.md"})
    assert resp.status_code == 404
    assert "文件不存在" in resp.json()["detail"]
    assert (kb_dir(kb) / "a.md").is_file()
