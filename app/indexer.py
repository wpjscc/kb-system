"""后台索引 worker（按路径调度）。

- 启动时扫一遍所有路径状态（kb_paths），之后每 INDEX_INTERVAL_SECONDS（默认 60s）重扫一次；
  POST /api/kbs（新建/指向某路径）与 POST /api/kbs/{id}/resync 立即排队；
- 队列里是知识库路径（path），同一时间只跑一个同步（单 asyncio 任务 + 一个排队列表）；
  同一路径被多个知识库条目引用时只索引一次，大家读同一份状态与同一个集合；
- 状态 pending → syncing（带 progress）→ ready / failed，失败只写 last_error 不往外抛；
- 增量：manifest（sqlite kb_files，按 path 存）记 rel_path/mtime/size/chunks，没变的文件不重读不重嵌；
  改过的文件先按 file 删旧点再加新点；目录里消失的文件把点删掉并从 manifest 移除。
"""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import Any

import httpx

from . import bm25, db, embed, manifest, parsers, qdrant
from .chunker import Chunk
from .config import get_settings

log = logging.getLogger("kb.indexer")

QDRANT_TIMEOUT = 120.0


def empty_progress() -> dict[str, Any]:
    """一次同步开始时的进度骨架。"""
    return {
        "phase": "scan",
        "files_total": 0,
        "files_done": 0,
        "chunks_total": 0,
        "chunks_done": 0,
        "files_changed": 0,
        "files_removed": 0,
        "files_unchanged": 0,
        "files_skipped": 0,
        "embed_calls": 0,
    }


def build_points(
    path: str,
    rel_path: str,
    kind: str,
    chunks: list[Chunk],
    vectors: list[list[float]],
) -> list[dict[str, Any]]:
    """把块 + 稠密向量拼成 Qdrant 点：vector {"": dense, "bm25": sparse}，payload 带定位字段。"""
    points: list[dict[str, Any]] = []
    for index, (chunk, vector) in enumerate(zip(chunks, vectors)):
        payload: dict[str, Any] = {"path": path, "kind": kind, "chunk_index": index}
        payload.update(chunk.to_payload())
        payload["content"] = chunk.content
        sparse = bm25.sparse_vector(chunk.content)
        point_vector: dict[str, Any] = {"": vector}
        if sparse["indices"]:
            point_vector[qdrant.SPARSE_VECTOR_NAME] = sparse
        points.append(
            {
                "id": qdrant.point_id(path, rel_path, index),
                "payload": payload,
                "vector": point_vector,
            }
        )
    return points


class Indexer:
    """单 worker 的索引调度器：队列里是该同步的路径（path），一次只处理一个。"""

    def __init__(self) -> None:
        self._pending: list[str] = []
        self._pending_set: set[str] = set()
        self._wake = asyncio.Event()
        self._task: asyncio.Task | None = None

    # ------------------------------------------------------------ 排队

    def enqueue(self, path: str) -> None:
        path = str(path)
        if path in self._pending_set:
            return
        self._pending.append(path)
        self._pending_set.add(path)
        self._wake.set()

    def drop(self, path: str) -> None:
        """把某个路径从队列里摘掉（最后一个引用它的知识库被删时用）。"""
        path = str(path)
        if path in self._pending_set:
            self._pending_set.discard(path)
            self._pending = [item for item in self._pending if item != path]

    def pending(self) -> list[str]:
        return list(self._pending)

    # ------------------------------------------------------------ 生命周期

    async def start(self) -> None:
        """启动 worker：把上次残留的 syncing 复位成 pending，再把所有路径排进队列。"""
        if self._task is not None and not self._task.done():
            return
        states = db.list_path_states()
        for state in states:
            if state["status"] == "syncing":
                db.update_path_state(state["path"], status="pending")
        for state in states:
            self.enqueue(state["path"])
        self._task = asyncio.create_task(self._run(), name="kb-indexer")

    async def stop(self) -> None:
        task = self._task
        self._task = None
        if task is None:
            return
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):  # noqa: B014 - 停 worker 时不关心残留异常
            pass

    async def _run(self) -> None:
        while True:
            try:
                while self._pending:
                    path = self._pending.pop(0)
                    self._pending_set.discard(path)
                    await self.sync_path(path)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - 常驻循环不能因为一轮出错就退出
                log.exception("索引循环里出了未预期的错")

            interval = get_settings().index_interval_seconds
            self._wake.clear()
            if self._pending:
                continue
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=interval)
            except asyncio.TimeoutError:
                # 定时重扫：把现有路径重新排一遍
                for state in db.list_path_states():
                    self.enqueue(state["path"])

    # ------------------------------------------------------------ 同步一个路径

    async def sync_path(self, path: str) -> dict[str, Any]:
        """同步一个路径；任何失败都写 status=failed + last_error，不往外抛。"""
        state = db.get_path_state(path)
        if state is None:
            return {"path": path, "status": "missing"}

        progress = empty_progress()
        started = time.monotonic()
        db.update_path_state(path, status="syncing", last_error="", progress=progress)
        try:
            summary = await self._sync(path, progress, started)
        except Exception as exc:  # noqa: BLE001 - 失败只记状态，不抛给调度循环
            message = f"{type(exc).__name__}: {exc}"
            log.warning("路径 %s 同步失败: %s", path, message)
            progress["phase"] = "failed"
            progress["error"] = message[:300]
            try:
                db.update_path_state(
                    path, status="failed", last_error=message[:1000], progress=progress
                )
            except Exception:  # noqa: BLE001 - sqlite 也挂了就只能记日志
                log.exception("写 failed 状态失败（path=%s）", path)
            return {"path": path, "status": "failed", "error": message}
        return {"path": path, "status": "ready", **summary}

    async def _sync(
        self, path: str, progress: dict[str, Any], started: float
    ) -> dict[str, Any]:
        settings = get_settings()
        root = Path(path)
        if not root.is_dir():
            raise RuntimeError(f"知识库目录不存在: {root}")

        files = await asyncio.to_thread(parsers.iter_kb_files, root, settings.max_file_bytes)
        by_rel = {item.rel_path: item for item in files}
        stored = db.get_manifest(path)
        plan = manifest.plan_sync(
            {item.rel_path: {"mtime": item.mtime, "size": item.size} for item in files}, stored
        )
        progress.update(
            {
                "phase": "syncing",
                "files_total": len(files),
                "files_changed": plan.changed_count,
                "files_removed": len(plan.removed),
                "files_unchanged": len(plan.unchanged),
            }
        )
        db.update_path_state(path, progress=progress)

        name = qdrant.collection_name(path)
        errors: list[dict[str, str]] = []
        removed_any = bool(plan.removed)

        async with httpx.AsyncClient(timeout=QDRANT_TIMEOUT) as client:
            await qdrant.ensure_collection(client, name)

            # 1) 目录里消失的文件：删点 + 删 manifest 行
            for rel in plan.removed:
                await qdrant.delete_by_file(client, name, rel)
                db.delete_manifest_file(path, rel)

            # 2) 新增/改动的文件：先解析切块（拿到 chunks_total），再嵌入写点
            prepared: list[tuple[parsers.KbFile, list[Chunk]]] = []
            for rel in plan.added + plan.changed:
                kb_file = by_rel[rel]
                try:
                    parsed = await asyncio.to_thread(
                        parsers.parse_file, kb_file, settings.max_file_bytes
                    )
                    chunks = parsers.to_chunks(
                        parsed,
                        chunk_size=settings.chunk_size,
                        chunk_overlap=settings.chunk_overlap,
                    )
                except (parsers.ParseSkipped, parsers.ParseError) as exc:
                    # 单个文件解析不了不算整库失败：清掉旧点（如果以前索引过）并记进 progress
                    progress["files_skipped"] += 1
                    errors.append({"file": rel, "reason": str(exc)})
                    if rel in stored:
                        await qdrant.delete_by_file(client, name, rel)
                        db.delete_manifest_file(path, rel)
                        removed_any = True
                    continue
                prepared.append((kb_file, chunks))
                progress["chunks_total"] += len(chunks)
            if prepared:
                db.update_path_state(path, progress=progress)

            for kb_file, chunks in prepared:
                if not chunks:
                    # 解析出来是空文本：只清旧点、manifest 记 0 块
                    if kb_file.rel_path in stored:
                        await qdrant.delete_by_file(client, name, kb_file.rel_path)
                    db.upsert_manifest_file(
                        path, kb_file.rel_path, kb_file.mtime, kb_file.size, 0
                    )
                    progress["files_done"] += 1
                    db.update_path_state(path, progress=progress)
                    continue

                vectors, calls = await embed.embed_documents([chunk.content for chunk in chunks])
                progress["embed_calls"] += calls
                points = build_points(path, kb_file.rel_path, kb_file.kind, chunks, vectors)
                # 改过的文件：先按 file 删掉旧点，再把新点加进去
                await qdrant.delete_by_file(client, name, kb_file.rel_path)
                await qdrant.upsert_points(client, name, points)
                db.upsert_manifest_file(
                    path, kb_file.rel_path, kb_file.mtime, kb_file.size, len(chunks)
                )
                progress["files_done"] += 1
                progress["chunks_done"] += len(chunks)
                db.update_path_state(path, progress=progress)

            # 3) 删过点（删文件/改文件）后重建集合：Qdrant 1.12 的稀疏 doc_freq 统计不会在删点后
            #    扣减，idf 会越算越偏（常见词变负分、排序倒挂）；搬一次点即可重置，不用重嵌。
            if removed_any or plan.changed:
                try:
                    progress["compacted_points"] = await qdrant.rebuild_collection(client, name)
                except Exception:
                    # 重建中失败会把点弄丢：清掉 manifest，下一轮全量重嵌自愈
                    db.clear_manifest(path)
                    raise

            points_count = await qdrant.count_points(client, name)

        indexed_files = len(db.get_manifest(path))
        progress.update(
            {
                "phase": "done",
                "files_total": len(files),
                "files_done": len(files) - progress["files_skipped"],
                "points": points_count,
                "took_ms": int((time.monotonic() - started) * 1000),
            }
        )
        if errors:
            progress["errors"] = errors[:20]
        db.update_path_state(
            path,
            status="ready",
            files=indexed_files,
            chunks=points_count,
            last_error="",
            progress=progress,
            last_indexed_at=db.now_iso(),
        )
        return {
            "files": indexed_files,
            "chunks": points_count,
            "changed": plan.changed_count,
            "removed": len(plan.removed),
            "unchanged": len(plan.unchanged),
            "skipped": progress["files_skipped"],
            "embed_calls": progress["embed_calls"],
        }


_indexer: Indexer | None = None


def get_indexer() -> Indexer:
    """进程内单例：lifespan 起它，接口往里排队。"""
    global _indexer
    if _indexer is None:
        _indexer = Indexer()
    return _indexer
