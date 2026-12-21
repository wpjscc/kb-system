"""上传落盘与 .zip 自动解压。

约束：
- 只往该知识库自己的目录（KB_ROOT 下的一个子目录，接口层先用 pathguard 校验过）里写；
- 普通文件只取 basename（去掉目录部分与非法字符），同名直接覆盖，结果里带 overwritten；
- .zip 先遍历全部条目做预检（zip slip / 绝对路径 / 文件数 / 解压后总大小 / 损坏包），
  预检不过整包拒绝、一个字节都不写；预检过了再按相对目录结构解压（跳过目录项）；
- 写入前再确认一次目标路径的 realpath 仍在知识库目录内（挡符号链接），写失败转 500 中文原因。
"""

from __future__ import annotations

import os
import re
import unicodedata
import zipfile
from dataclasses import dataclass
from io import BytesIO
from typing import Any, Iterable

from fastapi import UploadFile

from .config import Settings, get_settings

READ_CHUNK = 1024 * 1024
MAX_FILENAME_LEN = 200
# 文件名里不允许出现的字符（路径分隔符留到最后一步之外：basename 已经去掉了目录部分）
_BAD_NAME_CHARS = set('/\\:*?"<>|')
_DRIVE_RE = re.compile(r"^[A-Za-z]:")


class UploadError(Exception):
    """上传失败。status_code 给接口层直接用，str(exc) 是中文原因。"""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


@dataclass
class _ZipEntry:
    """预检通过的 zip 条目：归一化后的相对路径 + 原始条目名 + ZipInfo。"""

    rel: str
    name: str
    info: zipfile.ZipInfo

    @property
    def size(self) -> int:
        return max(int(self.info.file_size or 0), 0)


# ---------------------------------------------------------------- 文件名与路径守卫


def sanitize_filename(raw: str) -> str:
    """把上传文件名压成安全的 basename（保留中文与扩展名）。

    - 去掉目录部分（/ 与 \\ 都当分隔符），只留最后一段；
    - 非法字符（/ \\ : * ? " < > |）、控制字符 → -；
    - 连续 - 合并、首尾空白与点去掉；空 / . / .. 直接拒绝。
    """
    text = str(raw or "").replace("\\", "/")
    text = text.rsplit("/", 1)[-1].strip()
    if not text:
        raise UploadError(400, "文件名不合法：上传的文件没有名字")
    cleaned: list[str] = []
    for ch in text:
        if ch in _BAD_NAME_CHARS or unicodedata.category(ch) in ("Cc", "Cf"):
            cleaned.append("-")
        else:
            cleaned.append(ch)
    name = "".join(cleaned)
    name = re.sub(r"-{2,}", "-", name).strip(" .")
    if len(name) > MAX_FILENAME_LEN:
        stem, dot, suffix = name.rpartition(".")
        if dot and len(suffix) <= 20:
            name = stem[: MAX_FILENAME_LEN - len(suffix) - 1].rstrip(" .") + "." + suffix
        else:
            name = name[:MAX_FILENAME_LEN].rstrip(" .")
    if not name or name in (".", ".."):
        raise UploadError(400, f"文件名不合法：{raw!r}")
    return name


def _within(path: str, root_real: str) -> bool:
    if root_real == "/":
        return path.startswith("/")
    return path == root_real or path.startswith(root_real + "/")


def _check_target(dest: str, target_real: str, label: str, status: int = 400) -> None:
    """写入前复核：目标的 realpath 必须仍在知识库目录内（挡符号链接越界）。"""
    real = os.path.realpath(dest)
    if not _within(real, target_real):
        raise UploadError(status, f"{label} 解析后越出知识库目录，已拒绝写入")


def _check_dir(target_dir: str) -> str:
    """确认知识库目录本身在 KB_ROOT 内，返回真实路径（接口层已过 pathguard，这里再兜一层）。"""
    if not os.path.isdir(target_dir):
        raise UploadError(400, "知识库目录不存在")
    target_real = os.path.realpath(target_dir)
    root_real = os.path.realpath(get_settings().kb_root)
    if not _within(target_real, root_real):
        raise UploadError(400, f"知识库目录必须在 {get_settings().kb_root} 之内")
    return target_real


# ---------------------------------------------------------------- 读上传字节


async def _read_limited(upload: UploadFile, limit: int, label: str) -> bytes:
    """按块读上传内容；超过单文件上限立刻报 413，不往磁盘写。"""
    chunks: list[bytes] = []
    total = 0
    while True:
        part = await upload.read(READ_CHUNK)
        if not part:
            break
        total += len(part)
        if total > limit:
            raise UploadError(
                413,
                f"文件「{label}」超过单文件上限 {limit} 字节（UPLOAD_MAX_BYTES 可调），未写入",
            )
        chunks.append(part)
    return b"".join(chunks)


# ---------------------------------------------------------------- zip 预检与解压


def _normalize_entry_name(name: str) -> str:
    """zip 条目的相对路径（posix）；不合法时抛 ValueError（中文原因）。"""
    raw = str(name or "").replace("\\", "/")
    if raw.startswith("/"):
        raise ValueError("是绝对路径")
    if _DRIVE_RE.match(raw):
        raise ValueError("带盘符，是绝对路径")
    if "\x00" in raw:
        raise ValueError("包含非法字符")
    parts: list[str] = []
    for part in raw.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            raise ValueError("包含 ..")
        parts.append(part)
    if not parts:
        raise ValueError("是空路径")
    return "/".join(parts)


def _precheck_zip(data: bytes, target_dir: str, target_real: str, settings: Settings) -> list[_ZipEntry]:
    """打开 zip 并遍历条目做全部预检；任何一条不过就整包拒绝（此时还没写任何文件）。"""
    try:
        archive = zipfile.ZipFile(BytesIO(data))
    except (zipfile.BadZipFile, OSError, ValueError, EOFError) as exc:
        raise UploadError(400, f"压缩包无法读取：不是有效的 zip（{exc}）") from exc

    entries: list[_ZipEntry] = []
    total_bytes = 0
    with archive:
        for info in archive.infolist():
            raw_name = info.filename
            if info.is_dir() or raw_name.endswith("/") or raw_name.endswith("\\"):
                continue  # 目录项跳过（目录由写文件时按需建）
            try:
                rel = _normalize_entry_name(raw_name)
            except ValueError as exc:
                raise UploadError(
                    400, f"压缩包含非法条目「{raw_name}」：{exc}，已拒绝整包"
                ) from exc
            if len(entries) >= settings.unzip_max_files:
                raise UploadError(
                    413,
                    f"压缩包内文件数超过上限 {settings.unzip_max_files}"
                    f"（UNZIP_MAX_FILES 可调），已拒绝整包",
                )
            size = max(int(info.file_size or 0), 0)
            total_bytes += size
            if total_bytes > settings.unzip_max_bytes:
                raise UploadError(
                    413,
                    f"压缩包解压后总大小超过上限 {settings.unzip_max_bytes} 字节"
                    f"（UNZIP_MAX_BYTES 可调），已拒绝整包",
                )
            # 目标路径守卫：现有祖先目录解析符号链接后必须仍在知识库目录内，目标本身不能是符号链接
            dest = os.path.join(target_dir, *rel.split("/"))
            ancestor = os.path.dirname(dest)
            while ancestor and not os.path.exists(ancestor):
                parent = os.path.dirname(ancestor)
                if parent == ancestor:
                    break
                ancestor = parent
            if ancestor and os.path.exists(ancestor):
                _check_target(ancestor, target_real, f"压缩包条目「{raw_name}」")
            if os.path.islink(dest):
                raise UploadError(
                    400, f"压缩包条目「{raw_name}」的目标是符号链接，已拒绝整包"
                )
            if os.path.exists(dest) and not _within(os.path.realpath(dest), target_real):
                raise UploadError(
                    400, f"压缩包条目「{raw_name}」的目标越出知识库目录，已拒绝整包"
                )
            entries.append(_ZipEntry(rel=rel, name=raw_name, info=info))
    return entries


def _extract_zip(
    data: bytes,
    entries: list[_ZipEntry],
    target_dir: str,
    target_real: str,
    settings: Settings,
) -> list[dict[str, Any]]:
    """按预检结果解压；中途失败（写不进 / 实际字节比声明的多）把这次写的文件清掉再报错。"""
    results: list[dict[str, Any]] = []
    written: list[str] = []
    created_dirs: list[str] = []
    total_written = 0
    try:
        with zipfile.ZipFile(BytesIO(data)) as archive:
            for entry in entries:
                dest = os.path.join(target_dir, *entry.rel.split("/"))
                parent = os.path.dirname(dest)
                if parent and not os.path.isdir(parent):
                    missing: list[str] = []
                    cur = parent
                    while cur and not os.path.isdir(cur):
                        missing.append(cur)
                        nxt = os.path.dirname(cur)
                        if nxt == cur:
                            break
                        cur = nxt
                    for path in reversed(missing):
                        os.mkdir(path)
                        created_dirs.append(path)
                _check_target(dest, target_real, f"压缩包条目「{entry.name}」")
                overwritten = os.path.exists(dest)
                try:
                    with archive.open(entry.info, "r") as src, open(dest, "wb") as out:
                        while True:
                            chunk = src.read(READ_CHUNK)
                            if not chunk:
                                break
                            total_written += len(chunk)
                            if total_written > settings.unzip_max_bytes:
                                raise UploadError(
                                    413,
                                    f"压缩包解压后总字节超过上限 {settings.unzip_max_bytes}"
                                    f"（UNZIP_MAX_BYTES 可调），已回滚本次写入",
                                )
                            out.write(chunk)
                except UploadError:
                    raise
                except (OSError, zipfile.BadZipFile, RuntimeError, ValueError) as exc:
                    raise UploadError(
                        500, f"解压「{entry.rel}」写入失败：{exc}"
                    ) from exc
                if dest not in written:
                    written.append(dest)
                results.append(
                    {
                        "path": entry.rel,
                        "bytes": os.path.getsize(dest),
                        "overwritten": overwritten,
                    }
                )
    except UploadError:
        _rollback(written, created_dirs)
        raise
    except Exception as exc:  # noqa: BLE001 - 兜底：任何意外都回滚再转中文错误
        _rollback(written, created_dirs)
        raise UploadError(400, f"压缩包解压失败：{type(exc).__name__}: {exc}") from exc
    return results


def _rollback(written: Iterable[str], created_dirs: Iterable[str]) -> None:
    """删掉这次新写的文件与新建的空目录（覆盖过的文件不恢复旧内容）。"""
    for path in written:
        try:
            os.remove(path)
        except OSError:
            pass
    for path in reversed(list(created_dirs)):
        try:
            os.rmdir(path)
        except OSError:
            pass


def _write_bytes(dest: str, data: bytes) -> None:
    """写一个普通文件（单测可替换它来模拟权限失败）。"""
    with open(dest, "wb") as handle:
        handle.write(data)


# ---------------------------------------------------------------- 对外入口


def _is_zip(name: str) -> bool:
    return name.lower().endswith(".zip") and len(name) > len(".zip")


async def save_uploads(uploads: list[UploadFile], target_dir: str) -> list[dict[str, Any]]:
    """把一批上传文件写进 target_dir，返回每文件结果。

    普通文件：取 basename 写到 target_dir 下，同名覆盖并标 overwritten；
    .zip：预检 → 按相对目录结构解压，返回 extracted 数量与解压出的相对路径列表。
    """
    settings = get_settings()
    target_real = _check_dir(target_dir)
    results: list[dict[str, Any]] = []

    for upload in uploads:
        original = str(upload.filename or "")
        try:
            name = sanitize_filename(original)
        except UploadError:
            if original.strip():
                raise
            raise UploadError(400, "文件名不合法：上传的文件没有名字") from None
        data = await _read_limited(upload, settings.upload_max_bytes, name)

        if _is_zip(name):
            entries = _precheck_zip(data, target_dir, target_real, settings)
            extracted = _extract_zip(data, entries, target_dir, target_real, settings)
            results.append(
                {
                    "name": name,
                    "original_name": original,
                    "bytes": len(data),
                    "saved_to": target_dir,
                    "kind": "zip",
                    "overwritten": any(item["overwritten"] for item in extracted),
                    "extracted": len(extracted),
                    "files": [item["path"] for item in extracted],
                    "entries": extracted,
                }
            )
            continue

        dest = os.path.join(target_dir, name)
        _check_target(dest, target_real, f"文件「{name}」")
        if os.path.isdir(dest):
            raise UploadError(400, f"目标位置已存在同名目录：{name}")
        overwritten = os.path.exists(dest)
        try:
            _write_bytes(dest, data)
        except OSError as exc:
            raise UploadError(500, f"写入文件「{name}」失败：{exc}") from exc
        results.append(
            {
                "name": name,
                "original_name": original,
                "bytes": len(data),
                "saved_to": dest,
                "kind": "file",
                "overwritten": overwritten,
            }
        )
    return results
