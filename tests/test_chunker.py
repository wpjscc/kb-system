"""切块单测：行号正确、覆盖全文、相邻块重叠、超长单行、pdf 页码、docx 段落号。"""

from __future__ import annotations

from app import chunker


def _lines(count: int, width: int = 50) -> list[str]:
    return [f"{i:04d} " + "x" * width for i in range(1, count + 1)]


def test_chunk_lines_line_numbers_match_source():
    lines = _lines(60)
    chunks = chunker.chunk_text("\n".join(lines), "a.md", max_chars=500, overlap_chars=50)

    assert len(chunks) >= 3
    for chunk in chunks:
        assert chunk.file == "a.md"
        assert chunk.line_start is not None and chunk.line_end is not None
        assert chunk.line_start <= chunk.line_end
        # 块内容就是原文对应行（行号没算错）
        assert chunk.content == "\n".join(lines[chunk.line_start - 1 : chunk.line_end])
        assert len(chunk.content) <= 500

    covered: set[int] = set()
    for chunk in chunks:
        covered.update(range(chunk.line_start, chunk.line_end + 1))
    assert covered == set(range(1, 61))

    # 相邻块有重叠，但起点必须前进
    assert chunks[0].line_end >= chunks[1].line_start
    for prev, nxt in zip(chunks, chunks[1:]):
        assert nxt.line_start > prev.line_start


def test_default_chunk_size_and_overlap_are_about_1000_and_100():
    lines = _lines(80, width=60)  # 每行约 65 字符
    chunks = chunker.chunk_text("\n".join(lines), "big.md")
    for chunk in chunks:
        assert len(chunk.content) <= 1000
    # 第一块约 1000 字符（14~15 行）
    assert 800 <= len(chunks[0].content) <= 1000
    # 相邻块重叠约 100 字符（1~2 行）
    overlap_lines = chunks[0].line_end - chunks[1].line_start + 1
    assert 1 <= overlap_lines <= 3
    first_line_of_next = lines[chunks[1].line_start - 1]
    assert first_line_of_next in chunks[0].content


def test_single_long_line_is_hard_split():
    long_line = "a" * 2500
    chunks = chunker.chunk_text(long_line, "long.txt", max_chars=1000, overlap_chars=100)
    assert len(chunks) == 3
    assert [len(c.content) for c in chunks] == [1000, 1000, 500]
    assert all(c.line_start == 1 and c.line_end == 1 for c in chunks)
    assert "".join(c.content for c in chunks) == long_line


def test_empty_and_whitespace_text_yield_no_chunks():
    assert chunker.chunk_text("", "a.md") == []
    assert chunker.chunk_text("   \n\n\t\n", "a.md") == []


def test_chunk_pages_keeps_page_number_and_does_not_cross_pages():
    pages = [(1, "第一页第一行\n第一页第二行"), (2, ""), (5, "第五页的内容")]
    chunks = chunker.chunk_pages(pages, "doc.pdf", max_chars=1000, overlap_chars=100)
    assert [c.page for c in chunks] == [1, 5]
    assert chunks[0].content == "第一页第一行\n第一页第二行"
    assert chunks[1].content == "第五页的内容"
    assert all(c.line_start is None and c.line_end is None for c in chunks)


def test_chunk_paragraphs_keeps_paragraph_numbers():
    paragraphs = [(1, "第一段"), (2, ""), (3, "第三段"), (4, "第四段")]
    chunks = chunker.chunk_paragraphs(paragraphs, "doc.docx", max_chars=1000, overlap_chars=0)
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.para_start == 1
    assert chunk.para_end == 4
    assert "第一段" in chunk.content and "第三段" in chunk.content
    assert chunk.page is None


def test_chunk_paragraphs_split_by_size():
    paragraphs = [(i, f"段落{i} " + "y" * 200) for i in range(1, 11)]
    chunks = chunker.chunk_paragraphs(paragraphs, "doc.docx", max_chars=500, overlap_chars=0)
    assert len(chunks) >= 4
    for chunk in chunks:
        assert chunk.para_start <= chunk.para_end
        assert len(chunk.content) <= 500


def test_to_payload_keeps_only_present_location_fields():
    chunk = chunker.Chunk(file="a.md", content="x", line_start=2, line_end=4)
    assert chunk.to_payload() == {"file": "a.md", "line_start": 2, "line_end": 4}
    pdf_chunk = chunker.Chunk(file="a.pdf", content="x", page=3)
    assert pdf_chunk.to_payload() == {"file": "a.pdf", "page": 3}
    docx_chunk = chunker.Chunk(file="a.docx", content="x", para_start=1, para_end=2)
    assert docx_chunk.to_payload() == {"file": "a.docx", "para_start": 1, "para_end": 2}
