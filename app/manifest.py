"""manifest 增量判定：只按 (mtime, size) 比，没变的文件不重读不重嵌。

纯函数、不碰 sqlite 与文件系统，方便单测。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

MTIME_PRECISION = 3


def fingerprint(mtime: float, size: int) -> tuple[float, int]:
    """(mtime, size) 指纹：mtime 取到毫秒，避免浮点尾差导致误判为「改过」。"""
    return (round(float(mtime), MTIME_PRECISION), int(size))


@dataclass
class SyncPlan:
    """一次同步要干的事：added / changed 要重嵌，removed 要清点，unchanged 直接跳过。"""

    added: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)

    @property
    def changed_count(self) -> int:
        return len(self.added) + len(self.changed)


def plan_sync(
    current: Mapping[str, Mapping[str, Any]],
    stored: Mapping[str, Mapping[str, Any]],
) -> SyncPlan:
    """current: 当前目录里支持的文件 {rel_path: {"mtime", "size"}}；
    stored: manifest 里记的 {rel_path: {"mtime", "size", ...}}。
    """
    added: list[str] = []
    changed: list[str] = []
    unchanged: list[str] = []

    for rel in sorted(current):
        cur = current[rel]
        old = stored.get(rel)
        if old is None:
            added.append(rel)
        elif fingerprint(cur["mtime"], cur["size"]) != fingerprint(old["mtime"], old["size"]):
            changed.append(rel)
        else:
            unchanged.append(rel)

    removed = sorted(rel for rel in stored if rel not in current)
    return SyncPlan(added=added, changed=changed, unchanged=unchanged, removed=removed)
