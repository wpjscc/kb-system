"""文档浏览：列目录、预览（原文 + 与索引一致的分块视图）、原文件类型与删除前的路径解析。

- 列目录沿用 parsers 的排除规则（排除目录、隐藏文件、锁文件、符号链接不列），但把不在扩展名
  白名单里的文件也列出来（supported=false + skipped_reason），供前端展示与删除；
- 预览里文本 / pdf / docx 的解析与切块直接用 parsers.parse_bytes + parsers.to_chunks，
  和索引写进 Qdrant 的块是同一套算法（同一份 CHUNK_SIZE / CHUNK_OVERLAP），不另造一套；
- 路径守卫：rel_path 不得是绝对路径、不得含 ..、realpath 必须在知识库目录内；
  越界抛 FilePathError（接口层转 400），文件不存在抛 FileNotFound（404）。
"""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import quote

from . import parsers
from .config import get_settings

MARKDOWN_EXTENSIONS = frozenset({".md", ".markdown"})
CODE_EXTENSIONS = frozenset(
    {
        ".php", ".py", ".js", ".jsx", ".ts", ".tsx", ".vue", ".css", ".scss", ".less",
        ".html", ".htm", ".xml", ".sh", ".bash", ".zsh", ".sql", ".go", ".java", ".rb",
        ".c", ".h", ".cpp", ".hpp", ".rs", ".kt", ".swift",
    }
)

# 不在白名单里的文件（图片、压缩包等）
UNSUPPORTED_REASON = "该文件类型不参与索引"

# 原文件下载用的 Content-Type（文本类统一 text/plain，按扩展名细分见 content_type_for）
CONTENT_TYPES = {
    ".pdf": "application/pdf",
    ".md": "text/markdown; charset=utf-8",
    ".markdown": "text/markdown; charset=utf-8",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}
TEXT_CONTENT_TYPE = "text/plain; charset=utf-8"
BINARY_CONTENT_TYPE = "application/octet-stream"


class FilePathError(Exception):
    """相对路径不合法（绝对路径 / 含 .. / 越界 / 指向目录）。str(exc) 是给用户看的中文原因。"""


class FileNotFound(Exception):
    """知识库目录里没有这个文件。"""


# ---------------------------------------------------------------- 路径守卫


def _normalize_root(root: str | os.PathLike[str]) -> str:
    text = os.fspath(root).rstrip("/")
    if not text:
        text = "/"
    if not text.startswith("/"):
        text = "/" + text
    return text


def _within(path: str, root: str) -> bool:
    """path 是否在 root 之下（二者都是规范化的绝对路径）。"""
    if root == "/":
        return path.startswith("/")
    return path.startswith(root.rstrip("/") + "/")


def resolve_file(root: str | os.PathLike[str], rel_path: str | None) -> tuple[Path, str]:
    """把库内相对路径解析成磁盘上的文件，返回 (文件路径, 规范化的 rel_path)。

    拒绝：空路径、含 NUL、绝对路径（/ 开头或带盘符）、任何一段是 `..`、normpath 越出库目录、
    符号链接解析后越出库目录；都不合法抛 FilePathError。文件不存在抛 FileNotFound，
    指向目录也按 FilePathError（接口层 400）。
    """
    root_norm = _normalize_root(root)
    raw = ("" if rel_path is None else str(rel_path)).strip()
    if not raw:
        raise FilePathError("缺少 path 参数：请传入知识库内的相对路径（如 notes/a.md）")
    if "\x00" in raw:
        raise FilePathError("path 包含非法字符")
    normalized = raw.replace("\\", "/")
    if normalized.startswith("/"):
        raise FilePathError("path 必须是知识库内的相对路径，不能以 / 开头")
    if len(normalized) > 1 and normalized[1] == ":":
        raise FilePathError("path 必须是知识库内的相对路径，不能带盘符")

    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    if any(part == ".." for part in parts):
        raise FilePathError("path 不能包含 ..（不能越出知识库目录）")
    if not parts:
        raise FilePathError("path 不能为空，也不能只指向知识库根目录")

    rel = "/".join(parts)
    candidate = os.path.normpath(os.path.join(root_norm, *parts))
    if not _within(candidate, root_norm):
        raise FilePathError(f"path 必须在知识库目录内（{root_norm}）")

    root_real = os.path.realpath(root_norm)
    real = os.path.realpath(candidate)
    if not _within(real, root_real):
        raise FilePathError("path 解析符号链接后越出了知识库目录")

    if not os.path.exists(candidate):
        raise FileNotFound(f"文件不存在：{rel}")
    if os.path.isdir(candidate):
        raise FilePathError(f"path 指向的是目录，不是文件：{rel}")
    if not os.path.isfile(candidate):
        raise FilePathError(f"path 不是普通文件：{rel}")
    return Path(candidate), rel


# ---------------------------------------------------------------- 列目录


def skipped_reason(supported: bool, size: int, limit: int) -> str | None:
    """不参与索引的原因；能参与索引时返回 None。"""
    if not supported:
        return UNSUPPORTED_REASON
    if size <= 0:
        return "文件为空，不参与索引"
    if size > limit:
        return f"文件超过大小上限（{size} > {limit} 字节），不参与索引"
    return None


def _describe_file(
    rel_path: str,
    name: str,
    st: os.stat_result,
    manifest: Mapping[str, Mapping[str, Any]],
    limit: int,
) -> dict[str, Any]:
    supported = parsers.classify(Path(name)) is not None
    entry = manifest.get(rel_path)
    chunks = int(entry.get("chunks") or 0) if entry else 0
    size = int(st.st_size)
    item: dict[str, Any] = {
        "rel_path": rel_path,
        "name": name,
        "size": size,
        "mtime": float(st.st_mtime),
        "supported": supported,
        "indexed": bool(entry is not None and chunks > 0),
        "chunks": chunks,
    }
    reason = skipped_reason(supported, size, limit)
    if reason:
        item["skipped_reason"] = reason
    return item


def list_files(
    root: str | os.PathLike[str],
    manifest: Mapping[str, Mapping[str, Any]] | None = None,
    max_bytes: int | None = None,
) -> list[dict[str, Any]]:
    """递归列库目录下的文件（按 rel_path 排序）。

    隐藏文件 / 隐藏目录 / 排除目录（node_modules、.git 等）/ 锁文件 / 符号链接都不列；
    不支持的扩展名照样列出来（supported=false + skipped_reason）。
    """
    limit = get_settings().max_file_bytes if max_bytes is None else int(max_bytes)
    stored = manifest or {}
    base = Path(root)
    if not base.is_dir():
        return []

    items: list[dict[str, Any]] = []
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        dirnames[:] = sorted(
            d
            for d in dirnames
            if not parsers.is_excluded_dir(d) and not (Path(dirpath) / d).is_symlink()
        )
        for fname in sorted(filenames):
            if parsers.is_hidden(fname) or fname in parsers.SKIPPED_BASENAMES:
                continue
            full = Path(dirpath) / fname
            if full.is_symlink():
                continue
            try:
                st = full.stat()
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            rel_path = full.relative_to(base).as_posix()
            items.append(_describe_file(rel_path, fname, st, stored, limit))
    items.sort(key=lambda item: item["rel_path"])
    return items


# ---------------------------------------------------------------- 预览


def text_kind(name: str) -> str:
    """文本文件的预览类型：markdown / code / text。"""
    suffix = Path(name).suffix.lower()
    if suffix in MARKDOWN_EXTENSIONS:
        return "markdown"
    if suffix in CODE_EXTENSIONS:
        return "code"
    return "text"


def _budget_segments(
    segments: Sequence[parsers.Segment], budget_chars: int
) -> tuple[list[parsers.Segment], bool]:
    """按字符预算截断抽取出来的文本（pdf 页 / docx 段），返回 (保留的段, 是否截断)。"""
    kept: list[parsers.Segment] = []
    used = 0
    for segment in segments:
        text = segment.text
        if used + len(text) <= budget_chars:
            kept.append(segment)
            used += len(text)
            continue
        remain = budget_chars - used
        if remain > 0:
            kept.append(parsers.Segment(text=text[:remain], page=segment.page, para=segment.para))
        return kept, True
    return kept, False


def _decode_truncated_text(data: bytes) -> str | None:
    """按字节截断读出来的文本：只差尾部不完整时裁掉残尾再解，别误判成别的编码。

    截断点落在 UTF-8 多字节字符中间时，末尾 1~3 个字节是不完整的序列；直接交给
    parsers.decode_text 会因为 utf-8 解码失败而回退 gb18030，把整篇中文解成乱码。
    这里只在「失败点就在末尾、前面都是合法 UTF-8」时裁掉残尾返回；其它情况
    （真的不是 UTF-8，比如 gb18030 文件）返回 None，交给 decode_text 去试别的编码。
    """
    for encoding in ("utf-8-sig", "utf-8"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError as exc:
            # exc.end == len(data) 说明坏在末尾；exc.start 是那串不完整序列的起点
            if exc.end != len(data) or exc.start < len(data) - 3:
                continue
            try:
                return data[: exc.start].decode(encoding)
            except UnicodeDecodeError:
                continue
    return None


def _chunks_payload(chunks: Sequence[Any]) -> list[dict[str, Any]]:
    """把 chunker.Chunk 转成接口返回体（index 与写进 Qdrant 的 chunk_index 一致，从 0 开始）。"""
    out: list[dict[str, Any]] = []
    for index, chunk in enumerate(chunks):
        item: dict[str, Any] = {"index": index, "content": chunk.content}
        if chunk.line_start is not None:
            item["line_start"] = chunk.line_start
        if chunk.line_end is not None:
            item["line_end"] = chunk.line_end
        if chunk.page is not None:
            item["page"] = chunk.page
        if chunk.para_start is not None:
            item["para_start"] = chunk.para_start
        if chunk.para_end is not None:
            item["para_end"] = chunk.para_end
        out.append(item)
    return out


def build_preview(
    root: str | os.PathLike[str],
    rel_path: str | None,
    manifest: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    max_bytes: int | None = None,
    preview_max_bytes: int | None = None,
) -> dict[str, Any]:
    """文档详情 + 预览分块视图。

    返回体（顶层）：file / name / size / mtime / supported / indexed / indexed_chunks /
    truncated / chunk_count / chunks，再加按类型不同的字段：
    - 文本：kind = markdown | code | text，content、line_count、chunks[{index, line_start, line_end, content}]；
    - pdf：kind = pdf，pages[{page, text}]、page_count、chunks[{index, page, content}]；
    - docx：kind = docx，paragraphs[{index, text}]、paragraph_count、chunks[{index, para_start, para_end, content}]；
    - 不参与索引 / 解析不了：kind = unsupported，reason 是中文原因，chunks 为空数组。
    内容超过 preview_max_bytes（默认 1MB）时只返回前一部分并标 truncated=true，
    这时 chunks 只基于返回的那部分内容计算。
    """
    settings = get_settings()
    limit = settings.max_file_bytes if max_bytes is None else int(max_bytes)
    preview_limit = settings.preview_max_bytes if preview_max_bytes is None else int(preview_max_bytes)
    stored = manifest or {}

    file_path, rel = resolve_file(root, rel_path)
    st = file_path.stat()
    size = int(st.st_size)
    entry = stored.get(rel)
    indexed_chunks = int(entry.get("chunks") or 0) if entry else 0
    kind = parsers.classify(file_path)

    payload: dict[str, Any] = {
        "file": rel,
        "name": file_path.name,
        "size": size,
        "mtime": float(st.st_mtime),
        "supported": kind is not None,
        "indexed": bool(entry is not None and indexed_chunks > 0),
        "indexed_chunks": indexed_chunks,
        "truncated": False,
        "chunk_count": 0,
        "chunks": [],
    }
    reason = skipped_reason(kind is not None, size, limit)
    if reason:
        payload["skipped_reason"] = reason
    if kind is None:
        payload.update(kind="unsupported", reason=UNSUPPORTED_REASON)
        return payload

    if kind == "text":
        # 大文本只读前 preview_limit 字节，避免把超大文件整个读进内存
        truncated = size > preview_limit
        with file_path.open("rb") as handle:
            data = handle.read(preview_limit)
        if parsers.looks_binary(data):
            payload.update(kind="unsupported", reason="文件内容像二进制，不参与索引")
            return payload
        text = _decode_truncated_text(data) if truncated else None
        if text is None:
            text = parsers.decode_text(data)
        parsed = parsers.ParsedFile(
            file=rel, kind="text", segments=[parsers.Segment(text=text)]
        )
        chunks = parsers.to_chunks(
            parsed,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        payload.update(
            kind=text_kind(file_path.name),
            content=text,
            line_count=len(text.splitlines()),
            truncated=bool(truncated),
            chunks=_chunks_payload(chunks),
        )
        payload["chunk_count"] = len(payload["chunks"])
        return payload

    data = file_path.read_bytes()
    try:
        parsed = parsers.parse_bytes(rel, kind, data)
    except (parsers.ParseSkipped, parsers.ParseError) as exc:
        payload.update(kind="unsupported", reason=str(exc))
        return payload

    segments, truncated = _budget_segments(parsed.segments, preview_limit)
    kept = parsers.ParsedFile(file=rel, kind=kind, segments=segments)
    chunks = parsers.to_chunks(
        kept,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    if kind == "pdf":
        pages = [{"page": segment.page, "text": segment.text} for segment in segments]
        payload.update(kind="pdf", pages=pages, page_count=len(pages))
    else:  # docx
        paragraphs = [{"index": segment.para, "text": segment.text} for segment in segments]
        payload.update(kind="docx", paragraphs=paragraphs, paragraph_count=len(paragraphs))
    payload["truncated"] = bool(truncated)
    payload["chunks"] = _chunks_payload(chunks)
    payload["chunk_count"] = len(payload["chunks"])
    return payload


# ---------------------------------------------------------------- 原文件响应头


def content_type_for(name: str) -> str:
    """原文件下载的 Content-Type（按扩展名）。"""
    suffix = Path(name).suffix.lower()
    if suffix in CONTENT_TYPES:
        return CONTENT_TYPES[suffix]
    if suffix in parsers.TEXT_EXTENSIONS:
        return TEXT_CONTENT_TYPE
    return BINARY_CONTENT_TYPE


def inline_disposition(name: str) -> str:
    """Content-Disposition: inline（浏览器里直接打开）；非 ASCII 文件名用 RFC 5987 编码。"""
    ascii_name = "".join(
        ch if 32 <= ord(ch) < 127 and ch not in '"\\;' else "_" for ch in name
    ) or "file"
    return f"inline; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(name, safe='')}"
