"""Qdrant REST 客户端（直接用 httpx，不引 qdrant-client）。

每个知识库路径一个 collection：名字由路径决定（kb_ + sha1(path) 前 12 位），指向同一路径的
知识库共用同一个集合；同时有 dense 向量（768 维、Cosine）与稀疏向量 bm25
（sparse_vectors.bm25.modifier = idf）。点用 uuid5 确定性 id，payload 里带 path / file /
content / 定位字段（line_start、line_end / page / para_start、para_end）。
"""

from __future__ import annotations

import hashlib
import uuid
from typing import Any

import httpx

from . import bm25
from .config import get_settings

COLLECTION_PREFIX = "kb_"
SPARSE_VECTOR_NAME = bm25.SPARSE_VECTOR_NAME
DENSE_DIM = 768
UPSERT_BATCH = 64
QUERY_TIMEOUT = 60.0


class QdrantError(RuntimeError):
    """Qdrant 调用失败（连不上、返回 4xx/5xx、响应形状不对）。"""


def collection_name(path: str) -> str:
    """集合名由路径决定：kb_ + sha1(path)[:12]。

    同一路径恒定（共用向量库），不同路径不同；只用十六进制字符，满足 Qdrant 集合名限制。
    """
    digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:12]
    return f"{COLLECTION_PREFIX}{digest}"


def collection_body(dim: int = DENSE_DIM) -> dict[str, Any]:
    """建集合的请求体：匿名 dense（768, Cosine）+ 命名 sparse bm25（idf modifier）。"""
    return {
        "vectors": {"size": int(dim), "distance": "Cosine"},
        "sparse_vectors": {SPARSE_VECTOR_NAME: {"modifier": "idf"}},
    }


def point_id(path: str, rel_path: str, chunk_index: int) -> str:
    """确定性点 id：同一路径、同一文件、同一块序号永远得到同一个 uuid。"""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"kb:{path}:{rel_path}:{int(chunk_index)}"))


def _url(path: str) -> str:
    return f"{get_settings().qdrant_url}{path}"


async def _request(
    client: httpx.AsyncClient,
    method: str,
    path: str,
    *,
    json_body: Any = None,
    timeout: float | None = None,
) -> httpx.Response:
    try:
        return await client.request(
            method,
            _url(path),
            json=json_body,
            timeout=timeout or QUERY_TIMEOUT,
        )
    except httpx.HTTPError as exc:
        raise QdrantError(f"连不上 Qdrant（{_url(path)}）：{exc}") from exc


def _fail(resp: httpx.Response, what: str) -> QdrantError:
    return QdrantError(f"Qdrant {what} 失败：HTTP {resp.status_code} {resp.text[:300]}")


async def ensure_collection(client: httpx.AsyncClient, name: str, dim: int = DENSE_DIM) -> None:
    """集合不存在就建；已存在（GET 200）直接返回。"""
    resp = await _request(client, "GET", f"/collections/{name}")
    if resp.status_code == 200:
        return
    if resp.status_code != 404:
        raise _fail(resp, f"查询集合 {name}")
    resp = await _request(client, "PUT", f"/collections/{name}", json_body=collection_body(dim))
    if resp.status_code >= 400:
        raise _fail(resp, f"创建集合 {name}")


async def list_collections(client: httpx.AsyncClient) -> list[str]:
    """列出全部集合名（启动时清理旧规则集合用）。"""
    resp = await _request(client, "GET", "/collections")
    if resp.status_code >= 400:
        raise _fail(resp, "列集合")
    try:
        return [item["name"] for item in resp.json()["result"]["collections"]]
    except (ValueError, KeyError, TypeError) as exc:
        raise QdrantError(f"Qdrant 列集合返回形状不对: {resp.text[:300]}") from exc


async def delete_collection(client: httpx.AsyncClient, name: str) -> None:
    """删集合；本来就不存在（404）当成功。"""
    resp = await _request(client, "DELETE", f"/collections/{name}")
    if resp.status_code >= 400 and resp.status_code != 404:
        raise _fail(resp, f"删除集合 {name}")


async def upsert_points(client: httpx.AsyncClient, name: str, points: list[dict[str, Any]]) -> int:
    """分批写入点（PUT /points?wait=true），返回写进去的点数。"""
    written = 0
    for start in range(0, len(points), UPSERT_BATCH):
        batch = points[start : start + UPSERT_BATCH]
        resp = await _request(
            client, "PUT", f"/collections/{name}/points?wait=true", json_body={"points": batch}
        )
        if resp.status_code >= 400:
            raise _fail(resp, f"写入 {name}")
        written += len(batch)
    return written


async def delete_by_file(client: httpx.AsyncClient, name: str, rel_path: str) -> None:
    """按 file 字段删掉这个文件的全部点（文件改过/被删时用）。"""
    body = {"filter": {"must": [{"key": "file", "match": {"value": rel_path}}]}}
    resp = await _request(
        client, "POST", f"/collections/{name}/points/delete?wait=true", json_body=body
    )
    if resp.status_code >= 400:
        raise _fail(resp, f"按文件删除 {name}::{rel_path}")


async def count_points(client: httpx.AsyncClient, name: str) -> int:
    """精确点数。"""
    resp = await _request(
        client, "POST", f"/collections/{name}/points/count", json_body={"exact": True}
    )
    if resp.status_code >= 400:
        raise _fail(resp, f"统计集合 {name} 的点数")
    try:
        return int(resp.json()["result"]["count"])
    except (ValueError, KeyError, TypeError) as exc:
        raise QdrantError(f"Qdrant 点数返回形状不对: {resp.text[:300]}") from exc


def _parse_points(resp: httpx.Response, name: str) -> list[dict[str, Any]]:
    if resp.status_code >= 400:
        raise _fail(resp, f"查询集合 {name}")
    try:
        points = resp.json()["result"]["points"]
    except (ValueError, KeyError, TypeError) as exc:
        raise QdrantError(f"Qdrant 查询返回形状不对: {resp.text[:300]}") from exc
    return [
        {
            "id": item.get("id"),
            "score": float(item.get("score") or 0.0),
            "payload": item.get("payload") or {},
        }
        for item in points
    ]


async def query_dense(
    client: httpx.AsyncClient, name: str, vector: list[float], limit: int
) -> list[dict[str, Any]]:
    """稠密向量查询（匿名 dense 向量，不带 using）。"""
    body = {"query": vector, "limit": int(limit), "with_payload": True, "with_vector": False}
    resp = await _request(client, "POST", f"/collections/{name}/points/query", json_body=body)
    return _parse_points(resp, name)


async def query_sparse(
    client: httpx.AsyncClient, name: str, sparse: dict[str, list], limit: int
) -> list[dict[str, Any]]:
    """稀疏 BM25 查询（using = bm25）。"""
    body = {
        "query": sparse,
        "using": SPARSE_VECTOR_NAME,
        "limit": int(limit),
        "with_payload": True,
        "with_vector": False,
    }
    resp = await _request(client, "POST", f"/collections/{name}/points/query", json_body=body)
    return _parse_points(resp, name)


async def scroll_points(
    client: httpx.AsyncClient, name: str, batch: int = 256
) -> list[dict[str, Any]]:
    """把集合里所有点连着标量和向量全部取出来（id/payload/vector）。"""
    points: list[dict[str, Any]] = []
    offset: Any = None
    while True:
        body: dict[str, Any] = {"limit": int(batch), "with_payload": True, "with_vector": True}
        if offset is not None:
            body["offset"] = offset
        resp = await _request(client, "POST", f"/collections/{name}/points/scroll", json_body=body)
        if resp.status_code >= 400:
            raise _fail(resp, f"滚动读取集合 {name}")
        try:
            result = resp.json()["result"]
        except (ValueError, KeyError, TypeError) as exc:
            raise QdrantError(f"Qdrant scroll 返回形状不对: {resp.text[:300]}") from exc
        for item in result.get("points", []):
            points.append(
                {"id": item["id"], "payload": item.get("payload") or {}, "vector": item["vector"]}
            )
        offset = result.get("next_page_offset")
        if not offset:
            break
    return points


async def rebuild_collection(client: httpx.AsyncClient, name: str, dim: int = DENSE_DIM) -> int:
    """把集合里的点连着向量搬进一个新建的同名集合，返回点数。

    Qdrant 1.12 的稀疏向量统计（idf modifier 用的 doc_freq）在删点后不会扣减，
    删过点的集合里常见词的 idf 会越算越偏甚至变负（分数倒挂）。删点后重建一次集合
    就能把统计重置回推值，不需要重新嵌入。
    """
    points = await scroll_points(client, name)
    await delete_collection(client, name)
    await ensure_collection(client, name, dim)
    if points:
        await upsert_points(client, name, points)
    return len(points)
