"""路径守卫：知识库路径只允许落在 KB_ROOT（默认 /kb）之下的已存在目录。

被拒绝时抛 PathGuardError，异常消息是给用户看的中文原因，接口层转成 400。
"""

from __future__ import annotations

import os

from .config import get_settings


class PathGuardError(Exception):
    """路径不合法。str(exc) 即中文原因。"""


def _is_within(path: str, root: str) -> bool:
    """path 是否等于 root 或在 root 之下（二者都是绝对规范路径）。"""
    if root == "/":
        return path.startswith("/")
    return path == root or path.startswith(root + "/")


def validate_kb_path(raw_path: str | None, kb_root: str | None = None) -> str:
    """校验知识库路径，返回规范化后的路径（normpath 结果，仍是用户填的 /kb/... 形式）。

    规则（按顺序）：
    1. 非空；
    2. 必须是绝对路径；
    3. 任何一段都不能是 `..`；
    4. normpath 之后必须落在 kb_root 之下，且不能就是 kb_root 本身；
    5. 必须是已存在的目录；
    6. realpath（解析符号链接）之后仍必须落在 kb_root 内，且不能是 kb_root 本身。
    """
    root = (kb_root if kb_root is not None else get_settings().kb_root)
    root = "/" if root == "/" else root.rstrip("/")
    if not root.startswith("/"):
        root = "/" + root

    if raw_path is None or not str(raw_path).strip():
        raise PathGuardError("路径不能为空")
    path = str(raw_path).strip()

    if "\x00" in path:
        raise PathGuardError("路径包含非法字符")
    if not path.startswith("/"):
        raise PathGuardError("路径必须是绝对路径（以 / 开头）")
    if any(part == ".." for part in path.split("/")):
        raise PathGuardError("路径不能包含 ..")

    norm = os.path.normpath(path)
    if not _is_within(norm, root):
        raise PathGuardError(f"路径必须在 {root} 之下")
    if norm == root:
        raise PathGuardError("路径不能是知识库根目录本身，请指定一个子目录")

    if not os.path.exists(norm):
        raise PathGuardError("目录不存在")
    if not os.path.isdir(norm):
        raise PathGuardError("路径不是目录")

    root_real = os.path.realpath(root)
    real = os.path.realpath(norm)
    if not _is_within(real, root_real):
        raise PathGuardError(f"路径必须在 {root} 之下（解析符号链接后越出根目录）")
    if real == root_real:
        raise PathGuardError("路径不能是知识库根目录本身，请指定一个子目录")
    if not os.path.isdir(real):
        raise PathGuardError("路径不是目录")

    return norm
