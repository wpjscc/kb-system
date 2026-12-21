"""采集与解析单测（不依赖 docker / 网络）。

覆盖：md 切块并带正确行号、pdf 抽文本（带页码）、docx 抽文本（带段落号）、
跳过不支持的扩展名、跳过二进制内容、跳过排除目录/隐藏文件/超大文件/符号链接。
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from app import parsers


# ---------------------------------------------------------------- 极简 PDF 生成器
# 容器里没有 reportlab，这里手写一个最小 PDF（Helvetica、纯 ASCII），pypdf 能正常抽文本。


def make_pdf(pages: list[list[str]]) -> bytes:
    objs: dict[int, bytes] = {}
    contents: list[bytes] = []
    for lines in pages:
        parts = ["BT", "/F1 12 Tf", "72 720 Td", "14 TL"]
        for index, line in enumerate(lines):
            escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            parts.append(f"({escaped}) Tj" if index == 0 else f"T* ({escaped}) Tj")
        parts.append("ET")
        contents.append("\n".join(parts).encode("latin-1"))

    objs[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objs[3] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
    page_ids: list[int] = []
    next_id = 4
    for stream in contents:
        page_id, content_id = next_id, next_id + 1
        next_id += 2
        objs[page_id] = (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]"
            b" /Resources << /Font << /F1 3 0 R >> >> /Contents " + f"{content_id} 0 R".encode() + b" >>"
        )
        objs[content_id] = (
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream"
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids).encode()
    objs[2] = b"<< /Type /Pages /Kids [" + kids + b"] /Count " + str(len(page_ids)).encode() + b" >>"

    total = max(objs)
    out = bytearray(b"%PDF-1.4\n")
    offsets: dict[int, int] = {}
    for oid in range(1, total + 1):
        offsets[oid] = len(out)
        out += f"{oid} 0 obj\n".encode() + objs[oid] + b"\nendobj\n"
    xref_pos = len(out)
    out += f"xref\n0 {total + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for oid in range(1, total + 1):
        out += f"{offsets[oid]:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {total + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode()
    return bytes(out)


def make_docx(paragraphs: list[str], table: list[list[str]] | None = None) -> bytes:
    import docx

    document = docx.Document()
    for text in paragraphs:
        document.add_paragraph(text)
    if table:
        grid = document.add_table(rows=len(table), cols=len(table[0]))
        for row_index, row in enumerate(table):
            for col_index, cell in enumerate(row):
                grid.cell(row_index, col_index).text = cell
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


# ---------------------------------------------------------------- 采集：白名单 + 跳过规则


def test_iter_kb_files_whitelist(tmp_path: Path):
    for name in ["a.md", "sub/b.txt", "code.py", "conf.yml", "cfg.yaml", "page.html",
                 "style.css", "q.sql", "run.sh", "app.js", "app.ts", "data.json",
                 "doc.pdf", "doc.docx"]:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("x", encoding="utf-8")

    found = {item.rel_path for item in parsers.iter_kb_files(tmp_path)}
    assert found == {
        "a.md", "sub/b.txt", "code.py", "conf.yml", "cfg.yaml", "page.html",
        "style.css", "q.sql", "run.sh", "app.js", "app.ts", "data.json",
        "doc.pdf", "doc.docx",
    }


def test_iter_kb_files_skips_unsupported_and_hidden_and_symlink(tmp_path: Path):
    (tmp_path / "good.md").write_text("ok", encoding="utf-8")
    (tmp_path / "program.exe").write_bytes(b"MZ\x00\x00")
    (tmp_path / "archive.zip").write_bytes(b"PK\x03\x04")
    (tmp_path / "legacy.doc").write_bytes(b"\xd0\xcf\x11\xe0")
    (tmp_path / ".hidden.md").write_text("secret", encoding="utf-8")
    (tmp_path / "package-lock.json").write_text("{}", encoding="utf-8")

    outside = tmp_path.parent / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    (tmp_path / "link.txt").symlink_to(outside)

    assert [item.rel_path for item in parsers.iter_kb_files(tmp_path)] == ["good.md"]


def test_iter_kb_files_skips_excluded_dirs(tmp_path: Path):
    for name in ["node_modules/a.md", ".git/HEAD.txt", "__pycache__/x.py", "dist/b.js",
                 "build/c.js", "storage/d.md", ".venv/e.py"]:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("x", encoding="utf-8")
    (tmp_path / "keep.md").write_text("x", encoding="utf-8")

    assert [item.rel_path for item in parsers.iter_kb_files(tmp_path)] == ["keep.md"]


def test_iter_kb_files_skips_oversized_and_empty(tmp_path: Path):
    (tmp_path / "keep.md").write_text("x", encoding="utf-8")
    (tmp_path / "empty.md").write_bytes(b"")
    big = tmp_path / "big.md"
    with big.open("wb") as handle:
        handle.truncate(5 * 1024 * 1024 + 1)  # 稀疏文件，只改大小

    assert [item.rel_path for item in parsers.iter_kb_files(tmp_path)] == ["keep.md"]
    # 上限可调：放大到 6MB 后大文件会被收进来
    relaxed = [item.rel_path for item in parsers.iter_kb_files(tmp_path, max_bytes=6 * 1024 * 1024)]
    assert set(relaxed) == {"keep.md", "big.md"}


def test_parse_file_skips_oversized(tmp_path: Path):
    big = tmp_path / "big.md"
    big.write_text("x" * 200, encoding="utf-8")
    kb_file = parsers.KbFile("big.md", big, "text", 0.0, 200)
    with pytest.raises(parsers.ParseSkipped):
        parsers.parse_file(kb_file, max_bytes=100)


# ---------------------------------------------------------------- 二进制 / 文本


def test_looks_binary_detects_nul_and_control_bytes():
    assert parsers.looks_binary(b"abc\x00def") is True
    assert parsers.looks_binary(b"\x01\x02\x03\x04\x05") is True
    assert parsers.looks_binary("中文文本\n第二行\t".encode("utf-8")) is False


def test_binary_text_file_is_skipped(tmp_path: Path):
    target = tmp_path / "binary.txt"
    target.write_bytes(b"abc\x00\x00\x00def")
    kb_file = parsers.KbFile("binary.txt", target, "text", 0.0, 9)
    with pytest.raises(parsers.ParseSkipped):
        parsers.parse_file(kb_file)


def test_markdown_chunks_have_correct_line_numbers(tmp_path: Path):
    lines = [f"第 {i} 行：蓝莓协议说明内容。" for i in range(1, 41)]
    target = tmp_path / "note.md"
    target.write_text("\n".join(lines), encoding="utf-8")
    kb_file = parsers.KbFile("note.md", target, "text", 0.0, target.stat().st_size)

    parsed = parsers.parse_file(kb_file)
    assert parsed.kind == "text"
    chunks = parsers.to_chunks(parsed, chunk_size=200, chunk_overlap=20)
    assert len(chunks) >= 2
    for chunk in chunks:
        assert chunk.file == "note.md"
        assert chunk.content == "\n".join(lines[chunk.line_start - 1 : chunk.line_end])
        assert "蓝莓协议" in chunk.content
    assert chunks[0].line_start == 1
    assert chunks[-1].line_end == 40


def test_utf8_bom_and_gbk_text_decoded(tmp_path: Path):
    bom = tmp_path / "bom.md"
    bom.write_bytes("蓝莓协议".encode("utf-8-sig"))
    parsed = parsers.parse_file(parsers.KbFile("bom.md", bom, "text", 0.0, bom.stat().st_size))
    assert parsed.segments[0].text.startswith("蓝莓协议")

    gbk = tmp_path / "gbk.txt"
    gbk.write_bytes("蓝莓协议".encode("gb18030"))
    parsed_gbk = parsers.parse_file(parsers.KbFile("gbk.txt", gbk, "text", 0.0, gbk.stat().st_size))
    assert "蓝莓协议" in parsed_gbk.segments[0].text


# ---------------------------------------------------------------- PDF / docx


def test_pdf_pages_are_extracted_with_page_numbers(tmp_path: Path):
    target = tmp_path / "report.pdf"
    target.write_bytes(
        make_pdf([["BLUEBERRY_PROTOCOL first page", "second line"], ["page two content"]])
    )
    kb_file = parsers.KbFile("report.pdf", target, "pdf", 0.0, target.stat().st_size)

    parsed = parsers.parse_file(kb_file)
    assert parsed.kind == "pdf"
    assert [segment.page for segment in parsed.segments] == [1, 2]
    assert "BLUEBERRY_PROTOCOL" in parsed.segments[0].text
    assert "page two content" in parsed.segments[1].text

    chunks = parsers.to_chunks(parsed, chunk_size=1000, chunk_overlap=100)
    assert [chunk.page for chunk in chunks] == [1, 2]
    assert chunks[0].file == "report.pdf"
    assert "BLUEBERRY_PROTOCOL" in chunks[0].content


def test_broken_pdf_raises_parse_error(tmp_path: Path):
    target = tmp_path / "broken.pdf"
    target.write_bytes(b"%PDF-1.4 this is not a real pdf")
    kb_file = parsers.KbFile("broken.pdf", target, "pdf", 0.0, target.stat().st_size)
    with pytest.raises((parsers.ParseError, parsers.ParseSkipped)):
        parsers.parse_file(kb_file)


def test_empty_pdf_is_skipped(tmp_path: Path):
    target = tmp_path / "blank.pdf"
    target.write_bytes(make_pdf([[""]]))
    kb_file = parsers.KbFile("blank.pdf", target, "pdf", 0.0, target.stat().st_size)
    with pytest.raises(parsers.ParseSkipped):
        parsers.parse_file(kb_file)


def test_docx_paragraphs_are_extracted_with_indices(tmp_path: Path):
    target = tmp_path / "manual.docx"
    target.write_bytes(make_docx(["蓝莓协议是内部规范。", "", "第二条：仅限内部使用。"]))
    kb_file = parsers.KbFile("manual.docx", target, "docx", 0.0, target.stat().st_size)

    parsed = parsers.parse_file(kb_file)
    assert parsed.kind == "docx"
    texts = [segment.text for segment in parsed.segments]
    assert texts == ["蓝莓协议是内部规范。", "第二条：仅限内部使用。"]
    assert [segment.para for segment in parsed.segments] == [1, 3]  # 空段落跳过但段落号保留

    chunks = parsers.to_chunks(parsed, chunk_size=1000, chunk_overlap=100)
    assert len(chunks) == 1
    assert chunks[0].para_start == 1 and chunks[0].para_end == 3
    assert "蓝莓协议" in chunks[0].content
    assert chunks[0].file == "manual.docx"


def test_docx_tables_are_extracted(tmp_path: Path):
    target = tmp_path / "table.docx"
    target.write_bytes(make_docx(["标题段"], table=[["字段", "值"], ["密钥", "BLUEBERRY_PROTOCOL"]]))
    parsed = parsers.parse_file(parsers.KbFile("table.docx", target, "docx", 0.0, target.stat().st_size))
    joined = "\n".join(segment.text for segment in parsed.segments)
    assert "BLUEBERRY_PROTOCOL" in joined


def test_broken_docx_raises_parse_error(tmp_path: Path):
    target = tmp_path / "broken.docx"
    target.write_bytes(b"not a docx zip")
    kb_file = parsers.KbFile("broken.docx", target, "docx", 0.0, target.stat().st_size)
    with pytest.raises((parsers.ParseError, parsers.ParseSkipped)):
        parsers.parse_file(kb_file)


def test_end_to_end_collect_and_chunk_directory(tmp_path: Path):
    """一个目录里混放支持/不支持/二进制/排除目录，只有该索引的会变成块。"""
    (tmp_path / "samples").mkdir()
    (tmp_path / "samples" / "a.md").write_text("蓝莓协议 说明\n第二行", encoding="utf-8")
    (tmp_path / "samples" / "b.pdf").write_bytes(make_pdf([["BLUEBERRY_PROTOCOL"]]))
    (tmp_path / "samples" / "c.docx").write_bytes(make_docx(["蓝莓协议 文档"]))
    (tmp_path / "samples" / "d.bin").write_bytes(b"\x00\x01")
    (tmp_path / "samples" / "node_modules").mkdir()
    (tmp_path / "samples" / "node_modules" / "e.md").write_text("不该被索引", encoding="utf-8")
    (tmp_path / "samples" / "binary.txt").write_bytes(b"has\x00nul")

    files = parsers.iter_kb_files(tmp_path)
    assert [item.rel_path for item in files] == [
        "samples/a.md", "samples/b.pdf", "samples/binary.txt", "samples/c.docx",
    ]

    all_chunks = []
    skipped = []
    for kb_file in files:
        try:
            parsed = parsers.parse_file(kb_file)
        except parsers.ParseSkipped as exc:
            skipped.append((kb_file.rel_path, str(exc)))
            continue
        all_chunks.extend(parsers.to_chunks(parsed, chunk_size=1000, chunk_overlap=100))

    assert [path for path, _ in skipped] == ["samples/binary.txt"]
    assert {chunk.file for chunk in all_chunks} == {"samples/a.md", "samples/b.pdf", "samples/c.docx"}
    assert all(chunk.content.strip() for chunk in all_chunks)
