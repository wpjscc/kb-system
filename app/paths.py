"""知识库目录工具：由名字生成安全目录名、在 KB_ROOT 下建目录、列出可用子目录。

所有写入都发生在 KB_ROOT（默认 /kb）之内，建完目录还会再过一遍 pathguard 的守卫
（realpath 必须仍在 /kb 内），不合法就把刚建的目录删掉再报错。
"""

from __future__ import annotations

import os
import re
import unicodedata

from .config import get_settings
from .pathguard import PathGuardError, validate_kb_path

MAX_NAME_LEN = 64
MAX_SUFFIX = 999
FALLBACK_NAME = "kb"
# 文件系统 / 路径里危险的字符，统一换成 -
_BAD_CHARS = set('/\\:*?"<>|\x00')


def _normalize_root(kb_root: str | None) -> str:
    root = kb_root if kb_root is not None else get_settings().kb_root
    root = "/" if root == "/" else root.rstrip("/")
    if not root.startswith("/"):
        root = "/" + root
    return root


def sanitize_dir_name(name: str) -> str:
    """把知识库名字转成安全的目录名（保留中文）。

    - / \\ NUL、控制字符、文件系统保留字符 → -；
    - 连续的点（..、...）→ -，首尾的空白与点去掉；
    - 连续空白/连字符合并成一个 -；
    - 超长截断到 MAX_NAME_LEN；清空后回退成 FALLBACK_NAME。
    """
    text = (name or "").strip()
    cleaned: list[str] = []
    for ch in text:
        if ch in _BAD_CHARS or unicodedata.category(ch) in ("Cc", "Cf"):
            cleaned.append("-")
        else:
            cleaned.append(ch)
    text = "".join(cleaned)
    text = re.sub(r"\.{2,}", "-", text)
    text = re.sub(r"\s+", "-", text)
    text = re.sub(r"-{2,}", "-", text)
    text = text.strip(" .-")
    if len(text) > MAX_NAME_LEN:
        text = text[:MAX_NAME_LEN].rstrip(" .-")
    return text or FALLBACK_NAME


def ensure_kb_dir(name: str, kb_root: str | None = None) -> str:
    """在 KB_ROOT 下按名字建目录（重名自动加 -2、-3…），返回校验过的绝对路径。"""
    root = _normalize_root(kb_root)
    base = sanitize_dir_name(name)
    try:
        os.makedirs(root, exist_ok=True)
    except OSError as exc:
        raise PathGuardError(f"无法创建知识库根目录 {root}：{exc}") from exc

    for index in range(1, MAX_SUFFIX + 1):
        dirname = base if index == 1 else f"{base}-{index}"
        candidate = os.path.join(root, dirname)
        try:
            os.mkdir(candidate)
        except FileExistsError:
            continue
        try:
            return validate_kb_path(candidate, root)
        except PathGuardError:
            # 建出来但守卫不认（比如根目录里有古怪链接）：删掉刚建的目录再报错
            try:
                os.rmdir(candidate)
            except OSError:
                pass
            raise
    raise PathGuardError(f"同名目录太多了（{base} 已用到 -{MAX_SUFFIX}），请换一个名字")


def list_kb_dirs(kb_root: str | None = None) -> list[str]:
    """列出 KB_ROOT 下一层可用子目录（绝对路径，按名字排序）。

    跳过隐藏目录（以 . 开头）与解析符号链接后跑出 /kb 的目录。
    """
    root = _normalize_root(kb_root)
    if not os.path.isdir(root):
        return []
    root_real = os.path.realpath(root)
    prefix = root_real.rstrip("/") + "/"
    try:
        entries = sorted(os.scandir(root), key=lambda item: item.name)
    except OSError:
        return []
    found: list[str] = []
    for entry in entries:
        if entry.name.startswith("."):
            continue
        try:
            if not entry.is_dir(follow_symlinks=True):
                continue
        except OSError:
            continue
        real = os.path.realpath(entry.path)
        if not real.startswith(prefix):
            continue
        found.append(os.path.join(root, entry.name))
    return found
