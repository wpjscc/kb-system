"""检索：dense（nomic-embed-text 768 维）+ sparse BM25 两路，可只用其中一路。

hybrid：两路各取候选（top_k*4 或 20），各自 min-max 归一化后加权合并（默认 dense 0.7 / 关键词 0.3）。
返回项：{file, score, snippet(≤600 字), line_start/line_end 或 page 或 para_start/para_end}。
"""

from __future__ import annotations

from typing import Any

import httpx

from . import bm25, db, embed, qdrant
from .config import get_settings

SNIPPET_MAX = 600
VALID_MODES = ("hybrid", "keyword", "vector")
MAX_TOP_K = 50
SEARCH_TIMEOUT = 120.0


class KBNotFound(LookupError):
    """知识库不存在。"""


class KBNotReady(RuntimeError):
    """知识库还没索引完成（不是 ready）。"""


class SearchError(ValueError):
    """查询参数不对（空查询、非法 mode、top_k 超范围）。"""


def min_max(scores: dict[str, float]) -> dict[str, float]:
    """min-max 归一化到 0~1；所有分相同时都当 1.0。"""
    if not scores:
        return {}
    low = min(scores.values())
    high = max(scores.values())
    if high <= low:
        return {key: 1.0 for key in scores}
    span = high - low
    return {key: (value - low) / span for key, value in scores.items()}


def fuse_scores(
    dense_scores: dict[str, float],
    sparse_scores: dict[str, float],
    *,
    vector_weight: float = 0.7,
) -> dict[str, float]:
    """两路分数合并：各归一化后 = vector_weight*dense + (1-vector_weight)*keyword。"""
    vector_weight = min(1.0, max(0.0, float(vector_weight)))
    keyword_weight = 1.0 - vector_weight
    dense_norm = min_max(dense_scores)
    sparse_norm = min_max(sparse_scores)
    ids = set(dense_norm) | set(sparse_norm)
    return {
        point_id: vector_weight * dense_norm.get(point_id, 0.0)
        + keyword_weight * sparse_norm.get(point_id, 0.0)
        for point_id in ids
    }


def snippet_of(content: str, limit: int = SNIPPET_MAX) -> str:
    """片段：最多 limit 个字符，超长截断并以省略号结尾。"""
    text = (content or "").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def make_hit(payload: dict[str, Any], score: float, *, include_content: bool = False) -> dict[str, Any]:
    """把点的 payload + 分数转成检索结果。

    include_content=True 时额外带上块全文（问答拼上下文用），默认只给截断后的 snippet。
    """
    hit: dict[str, Any] = {
        "file": payload.get("file", ""),
        "score": round(float(score), 6),
        "snippet": snippet_of(payload.get("content", "")),
    }
    for key in ("line_start", "line_end", "page", "para_start", "para_end", "kind", "chunk_index"):
        if key in payload:
            hit[key] = payload[key]
    if include_content:
        hit["content"] = payload.get("content", "")
    return hit


def _points_by_id(points: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(point["id"]): point for point in points}


async def search(
    kb_id: int,
    query: str,
    top_k: int = 6,
    mode: str = "hybrid",
    *,
    include_content: bool = False,
) -> list[dict[str, Any]]:
    """检索一个知识库，返回排序后的命中列表（最高的在前）。

    集合名取该知识库路径的 collection（kb_paths）——指向同一路径的知识库查的是同一个集合。
    """
    kb = db.get_kb(kb_id)
    if kb is None:
        raise KBNotFound(f"知识库 {kb_id} 不存在")
    if kb.get("status") != "ready":
        raise KBNotReady(f"知识库 {kb_id} 尚未就绪（当前状态：{kb.get('status')}）")

    mode = (mode or "hybrid").strip().lower()
    if mode not in VALID_MODES:
        raise SearchError(f"mode 只能是 {'/'.join(VALID_MODES)}，收到 {mode!r}")
    text = (query or "").strip()
    if not text:
        raise SearchError("查询词不能为空")
    try:
        top_k = int(top_k)
    except (TypeError, ValueError) as exc:
        raise SearchError("top_k 必须是整数") from exc
    if top_k < 1 or top_k > MAX_TOP_K:
        raise SearchError(f"top_k 必须在 1~{MAX_TOP_K} 之间")
    if not kb.get("chunks"):
        return []

    name = kb.get("collection") or qdrant.collection_name(kb["path"])
    candidates = max(top_k * 4, 20)
    settings = get_settings()
    hits: list[dict[str, Any]]

    async with httpx.AsyncClient(timeout=SEARCH_TIMEOUT) as client:
        if mode == "vector":
            vector = await embed.embed_query(text)
            points = await qdrant.query_dense(client, name, vector, candidates)
            hits = [
                make_hit(p["payload"], p["score"], include_content=include_content)
                for p in points[:top_k]
            ]
        elif mode == "keyword":
            sparse = bm25.sparse_vector(text)
            if not sparse["indices"]:
                return []
            points = await qdrant.query_sparse(client, name, sparse, candidates)
            hits = [
                make_hit(p["payload"], p["score"], include_content=include_content)
                for p in points[:top_k]
            ]
        else:
            vector = await embed.embed_query(text)
            dense_points = await qdrant.query_dense(client, name, vector, candidates)
            sparse = bm25.sparse_vector(text)
            sparse_points: list[dict[str, Any]] = []
            if sparse["indices"]:
                sparse_points = await qdrant.query_sparse(client, name, sparse, candidates)

            dense_map = _points_by_id(dense_points)
            sparse_map = _points_by_id(sparse_points)
            fused = fuse_scores(
                {pid: p["score"] for pid, p in dense_map.items()},
                {pid: p["score"] for pid, p in sparse_map.items()},
                vector_weight=settings.vector_weight,
            )
            ordered = sorted(fused.items(), key=lambda item: item[1], reverse=True)[:top_k]
            hits = []
            for pid, score in ordered:
                point = dense_map.get(pid) or sparse_map.get(pid)
                if point is None:
                    continue
                hits.append(make_hit(point["payload"], score, include_content=include_content))
    return hits
