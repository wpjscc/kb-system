"""文本切块：按行滑动窗口（约 1000 字符、overlap 约 100），每块带 file 与 line_start/line_end。

PDF 的页与 docx 的段落共用同一套窗口算法，只是把「行号」换成「页码」或「段落号」。
切块只做纯文本运算，不读文件、不碰网络，方便单测。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


@dataclass
class Chunk:
    """一块文本 + 它在源文件里的位置。"""

    file: str
    content: str
    line_start: int | None = None
    line_end: int | None = None
    page: int | None = None
    para_start: int | None = None
    para_end: int | None = None

    def to_payload(self) -> dict[str, Any]:
        """定位字段（写进 Qdrant payload；空值不写）。"""
        data: dict[str, Any] = {"file": self.file}
        for key in ("line_start", "line_end", "page", "para_start", "para_end"):
            value = getattr(self, key)
            if value is not None:
                data[key] = value
        return data


def _split_long_units(units: list[tuple[int, str]], max_chars: int) -> list[tuple[int, str]]:
    """单条单位超过 max_chars 时按 max_chars 硬切；切出来的几段共用同一个行号/段落号。"""
    out: list[tuple[int, str]] = []
    for idx, text in units:
        if len(text) <= max_chars:
            out.append((idx, text))
            continue
        for start in range(0, len(text), max_chars):
            out.append((idx, text[start : start + max_chars]))
    return out


def _window_units(
    units: list[tuple[int, str]],
    max_chars: int,
    overlap_chars: int,
) -> list[tuple[int, int, str]]:
    """把 [(序号, 文本)] 按字符数装窗，返回 [(首序号, 末序号, 块文本)]。

    - 每块尽量装满 max_chars 字符；下一块的起点回退 overlap_chars 字符（按整行/整段回退）。
    - 保证每次至少前进一个单位，不会死循环；纯空白块不产出。
    """
    if max_chars <= 0:
        raise ValueError("max_chars 必须大于 0")
    overlap_chars = max(0, overlap_chars)
    if overlap_chars >= max_chars:
        overlap_chars = max_chars - 1

    flat = _split_long_units(units, max_chars)
    windows: list[tuple[int, int, str]] = []
    total = len(flat)
    i = 0
    while i < total:
        size = 0
        j = i
        while j < total:
            piece = flat[j][1]
            add = len(piece) + (1 if j > i else 0)  # 换行符占 1 个字符
            if j > i and size + add > max_chars:
                break
            size += add
            j += 1

        window = flat[i:j]
        content = "\n".join(text for _, text in window)
        if content.strip():
            windows.append((window[0][0], window[-1][0], content))

        if j >= total:
            break

        # 回退作下一块的开头：overlap_chars>0 时至少带回最后一个单位（行/段），
        # 再往前带直到总字符数超出 overlap_chars；至少前进一个单位，避免死循环
        if overlap_chars > 0 and j - i > 1:
            k = j - 1
            back = len(flat[k][1]) + 1
            while k > i + 1:
                candidate = len(flat[k - 1][1]) + 1
                if back + candidate > overlap_chars:
                    break
                back += candidate
                k -= 1
        else:
            k = j
        i = max(k, i + 1)
    return windows


def chunk_lines(
    lines: Sequence[str],
    file: str,
    max_chars: int = 1000,
    overlap_chars: int = 100,
) -> list[Chunk]:
    """按行切块：行号是 lines 里的 1-based 行号。"""
    units = [(n, line) for n, line in enumerate(lines, start=1)]
    return [
        Chunk(file=file, content=content, line_start=first, line_end=last)
        for first, last, content in _window_units(units, max_chars, overlap_chars)
    ]


def chunk_text(
    text: str,
    file: str,
    max_chars: int = 1000,
    overlap_chars: int = 100,
) -> list[Chunk]:
    """普通文本：按行切块，带 file 与行号。"""
    return chunk_lines(text.splitlines(), file, max_chars=max_chars, overlap_chars=overlap_chars)


def chunk_pages(
    pages: Sequence[tuple[int, str]],
    file: str,
    max_chars: int = 1000,
    overlap_chars: int = 100,
) -> list[Chunk]:
    """PDF：pages 是 [(页码, 该页文本)]；每块带 page（overlap 不跨页）。"""
    chunks: list[Chunk] = []
    for page_no, text in pages:
        if not text or not text.strip():
            continue
        for _, _, content in _window_units(
            [(n, line) for n, line in enumerate(text.splitlines(), start=1)],
            max_chars,
            overlap_chars,
        ):
            chunks.append(Chunk(file=file, content=content, page=page_no))
    return chunks


def chunk_paragraphs(
    paragraphs: Sequence[tuple[int, str]],
    file: str,
    max_chars: int = 1000,
    overlap_chars: int = 100,
) -> list[Chunk]:
    """docx：paragraphs 是 [(段落序号, 段落文本)]；每块带 para_start/para_end。"""
    units = [(no, text.strip()) for no, text in paragraphs if text and text.strip()]
    return [
        Chunk(file=file, content=content, para_start=first, para_end=last)
        for first, last, content in _window_units(units, max_chars, overlap_chars)
    ]
