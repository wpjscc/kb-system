"""知识库文件采集与解析。

- 递归扫知识库目录（容器里就是 /kb/<子目录>），只收扩展名白名单里的文件；
- 跳过隐藏文件/目录、排除目录（.git、node_modules、storage、dist、build、__pycache__ 等）、
  超过大小上限（默认 5MB）的文件、二进制内容（含 NUL 等控制字符）、符号链接；
- .md/.txt/代码文本按行切块（line_start/line_end），.pdf 用 pypdf 按页抽文本（page），
  .docx 用 python-docx 按段落抽文本（para_start/para_end）。
"""

from __future__ import annotations

import gzip
import io
import os
import stat
from dataclasses import dataclass, field
from pathlib import Path

from . import chunker
from .chunker import Chunk
from .config import get_settings

TEXT_EXTENSIONS = frozenset(
    {
        ".md", ".markdown", ".txt", ".rst", ".json", ".yml", ".yaml", ".toml", ".ini", ".conf",
        ".php", ".py", ".js", ".jsx", ".ts", ".tsx", ".vue", ".css", ".scss", ".less",
        ".html", ".htm", ".xml", ".sh", ".bash", ".zsh", ".sql", ".csv", ".go", ".java",
        ".rb", ".c", ".h", ".cpp", ".hpp", ".rs", ".kt", ".swift",
    }
)
PDF_EXTENSIONS = frozenset({".pdf"})
DOCX_EXTENSIONS = frozenset({".docx"})
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | PDF_EXTENSIONS | DOCX_EXTENSIONS

EXCLUDED_DIRS = frozenset(
    {
        ".git", ".hg", ".svn", ".idea", ".vscode", ".cache", ".pytest_cache", ".mypy_cache",
        ".tox", ".next", ".nuxt", ".venv", "venv", "node_modules", "storage", "dist", "build",
        "out", "target", "__pycache__", "vendor", "site-packages",
    }
)

SKIPPED_BASENAMES = frozenset(
    {"package-lock.json", "composer.lock", "yarn.lock", "pnpm-lock.yaml"}
)

MAX_PDF_PAGES = 2000


class ParseSkipped(Exception):
    """文件被跳过（二进制、加密、空文本等），不算失败。"""


class ParseError(Exception):
    """文件解析失败（坏 PDF / 坏 docx 等）。"""


@dataclass
class KbFile:
    """目录里一个待索引的文件。rel_path 用 posix 分隔符、相对知识库根。"""

    rel_path: str
    path: Path
    kind: str  # text | pdf | docx
    mtime: float
    size: int


@dataclass
class Segment:
    """解析出来的一段文本；pdf 带 page，docx 带 para。"""

    text: str
    page: int | None = None
    para: int | None = None


@dataclass
class ParsedFile:
    file: str
    kind: str
    segments: list[Segment] = field(default_factory=list)


# ---------------------------------------------------------------- 采集


def classify(path: Path) -> str | None:
    """返回 text / pdf / docx；不在白名单里返回 None。"""
    suffix = path.suffix.lower()
    if suffix in TEXT_EXTENSIONS:
        return "text"
    if suffix in PDF_EXTENSIONS:
        return "pdf"
    if suffix in DOCX_EXTENSIONS:
        return "docx"
    return None


def is_hidden(name: str) -> bool:
    return name.startswith(".")


def is_excluded_dir(name: str) -> bool:
    return is_hidden(name) or name in EXCLUDED_DIRS


def is_supported_name(name: str) -> bool:
    if is_hidden(name) or name in SKIPPED_BASENAMES:
        return False
    return classify(Path(name)) is not None


def iter_kb_files(root: str | os.PathLike[str], max_bytes: int | None = None) -> list[KbFile]:
    """递归扫目录，返回支持的、可索引的文件（按 rel_path 排序，结果稳定）。"""
    limit = get_settings().max_file_bytes if max_bytes is None else int(max_bytes)
    base = Path(root)
    if not base.is_dir():
        return []

    found: list[KbFile] = []
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        # 跳过排除目录与隐藏目录；符号链接目录不做递归
        dirnames[:] = sorted(
            d for d in dirnames if not is_excluded_dir(d) and not (Path(dirpath) / d).is_symlink()
        )
        for fname in sorted(filenames):
            if not is_supported_name(fname):
                continue
            full = Path(dirpath) / fname
            if full.is_symlink():
                continue
            kind = classify(full)
            if kind is None:
                continue
            try:
                st = full.stat()
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            if st.st_size <= 0 or st.st_size > limit:
                continue
            rel_path = full.relative_to(base).as_posix()
            found.append(KbFile(rel_path=rel_path, path=full, kind=kind, mtime=st.st_mtime, size=st.st_size))
    found.sort(key=lambda item: item.rel_path)
    return found


# ---------------------------------------------------------------- 读取与解析


def looks_binary(data: bytes) -> bool:
    """含 NUL 字节，或控制字符比例偏高 → 当二进制跳过。"""
    if not data:
        return False
    if b"\x00" in data:
        return True
    sample = data[:8192]
    control = sum(
        1 for byte in sample if (byte < 0x20 and byte not in (0x09, 0x0A, 0x0D)) or byte == 0x7F
    )
    return control / len(sample) > 0.1


def decode_text(data: bytes) -> str:
    """先按 utf-8（含 BOM）解，再退回 gb18030，最后容错替换。"""
    if data[:2] == b"\x1f\x8b":
        try:
            data = gzip.decompress(data)
        except OSError:
            pass
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _parse_text(rel_path: str, data: bytes) -> ParsedFile:
    if looks_binary(data):
        raise ParseSkipped("二进制内容")
    text = decode_text(data)
    if not text.strip():
        raise ParseSkipped("文本内容为空")
    return ParsedFile(file=rel_path, kind="text", segments=[Segment(text=text)])


def _parse_pdf(rel_path: str, data: bytes) -> ParsedFile:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:  # noqa: BLE001 - pypdf 抛的异常类型不稳定
                raise ParseSkipped("PDF 已加密，无法抽取文本") from exc
        pages = reader.pages
    except ParseSkipped:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ParseError(f"PDF 解析失败: {type(exc).__name__}: {exc}") from exc

    segments: list[Segment] = []
    for index, page in enumerate(pages[:MAX_PDF_PAGES], start=1):
        try:
            text = page.extract_text() or ""
        except Exception:  # noqa: BLE001 - 单页抽不出来就当空页
            text = ""
        if text.strip():
            segments.append(Segment(text=text, page=index))
    if not segments:
        raise ParseSkipped("PDF 没有可抽取的文本（可能是扫描件）")
    return ParsedFile(file=rel_path, kind="pdf", segments=segments)


def _parse_docx(rel_path: str, data: bytes) -> ParsedFile:
    import docx

    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:  # noqa: BLE001 - python-docx 的异常类型不稳定
        raise ParseError(f"docx 解析失败: {type(exc).__name__}: {exc}") from exc

    lines: list[str] = [paragraph.text for paragraph in document.paragraphs]
    # 表格按「单元格用 | 连接」当成额外段落，避免表格里的内容漏掉
    for table in document.tables:
        for row in table.rows:
            joined = " | ".join(cell.text.strip() for cell in row.cells)
            if joined.strip(" |"):
                lines.append(joined)

    segments = [
        Segment(text=text.strip(), para=index)
        for index, text in enumerate(lines, start=1)
        if text and text.strip()
    ]
    if not segments:
        raise ParseSkipped("docx 没有可抽取的文本")
    return ParsedFile(file=rel_path, kind="docx", segments=segments)


def parse_bytes(rel_path: str, kind: str, data: bytes) -> ParsedFile:
    """按类型解析字节内容（pdf/docx 走真实解析，文本做二进制检查与解码）。"""
    if kind == "text":
        return _parse_text(rel_path, data)
    if kind == "pdf":
        return _parse_pdf(rel_path, data)
    if kind == "docx":
        return _parse_docx(rel_path, data)
    raise ParseSkipped(f"不支持的扩展名: {rel_path}")


def parse_file(kb_file: KbFile, max_bytes: int | None = None) -> ParsedFile:
    """读文件并解析；跳过二进制/空文本抛 ParseSkipped，解析出错抛 ParseError。"""
    limit = get_settings().max_file_bytes if max_bytes is None else int(max_bytes)
    try:
        size = kb_file.path.stat().st_size
    except OSError as exc:
        raise ParseSkipped(f"文件读不到: {exc}") from exc
    if size > limit:
        raise ParseSkipped(f"文件超过大小上限（{size} > {limit} 字节）")
    try:
        data = kb_file.path.read_bytes()
    except OSError as exc:
        raise ParseSkipped(f"文件读不到: {exc}") from exc
    return parse_bytes(kb_file.rel_path, kb_file.kind, data)


# ---------------------------------------------------------------- 解析结果 → 块


def to_chunks(
    parsed: ParsedFile,
    *,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Chunk]:
    """把解析结果切成块：文本带行号、pdf 带页码、docx 带段落号。"""
    settings = get_settings()
    size = settings.chunk_size if chunk_size is None else int(chunk_size)
    overlap = settings.chunk_overlap if chunk_overlap is None else int(chunk_overlap)

    if parsed.kind == "text":
        text = "\n".join(segment.text for segment in parsed.segments)
        return chunker.chunk_text(text, parsed.file, max_chars=size, overlap_chars=overlap)
    if parsed.kind == "pdf":
        pages = [(segment.page or 0, segment.text) for segment in parsed.segments]
        return chunker.chunk_pages(pages, parsed.file, max_chars=size, overlap_chars=overlap)
    if parsed.kind == "docx":
        paragraphs = [(segment.para or 0, segment.text) for segment in parsed.segments]
        return chunker.chunk_paragraphs(paragraphs, parsed.file, max_chars=size, overlap_chars=overlap)
    return []
