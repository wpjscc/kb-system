"""Ollama 嵌入：POST {OLLAMA_URL}/api/embed，model=nomic-embed-text（768 维）。

nomic-embed-text 要求给文本加任务前缀：入库用 "search_document: "，查询用 "search_query: "。
"""

from __future__ import annotations

import httpx

from .config import get_settings

DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "
EMBED_DIM = 768
EMBED_TIMEOUT = 120.0


class EmbedError(RuntimeError):
    """嵌入调用失败（连不上 ollama、返回形状不对、维度不对）。"""


def with_prefix(text: str, kind: str = "document") -> str:
    prefix = QUERY_PREFIX if kind == "query" else DOCUMENT_PREFIX
    return prefix + text


def _validate(embeddings: object, expected_count: int) -> list[list[float]]:
    if not isinstance(embeddings, list) or len(embeddings) != expected_count:
        raise EmbedError(f"嵌入返回条数不对：期望 {expected_count}，实际 {type(embeddings).__name__}")
    vectors: list[list[float]] = []
    for item in embeddings:
        if not isinstance(item, list) or not item:
            raise EmbedError("嵌入返回里有空向量")
        if len(item) != EMBED_DIM:
            raise EmbedError(f"嵌入维度不是 {EMBED_DIM}，实际 {len(item)}")
        vectors.append([float(x) for x in item])
    return vectors


async def _embed_batch(
    client: httpx.AsyncClient, inputs: list[str]
) -> list[list[float]]:
    settings = get_settings()
    url = f"{settings.ollama_url}/api/embed"
    payload = {"model": settings.embed_model, "input": inputs}
    try:
        resp = await client.post(url, json=payload, timeout=EMBED_TIMEOUT)
    except httpx.HTTPError as exc:
        raise EmbedError(f"连不上 ollama 嵌入接口（{url}）：{exc}") from exc
    if resp.status_code >= 400:
        raise EmbedError(f"ollama 嵌入接口返回 {resp.status_code}: {resp.text[:300]}")
    try:
        body = resp.json()
    except ValueError as exc:
        raise EmbedError("ollama 嵌入接口返回的不是 JSON") from exc
    return _validate(body.get("embeddings"), len(inputs))


async def embed_texts(
    texts: list[str],
    *,
    kind: str = "document",
    client: httpx.AsyncClient | None = None,
) -> tuple[list[list[float]], int]:
    """批量嵌入，返回 (向量列表, HTTP 调用次数)。空输入不发起请求。"""
    if not texts:
        return [], 0
    settings = get_settings()
    batch_size = max(1, settings.embed_batch_size)
    prefixed = [with_prefix(text, kind) for text in texts]

    vectors: list[list[float]] = []
    calls = 0
    own_client = client is None
    http = client or httpx.AsyncClient(timeout=EMBED_TIMEOUT)
    try:
        for start in range(0, len(prefixed), batch_size):
            batch = prefixed[start : start + batch_size]
            vectors.extend(await _embed_batch(http, batch))
            calls += 1
    finally:
        if own_client:
            await http.aclose()
    return vectors, calls


async def embed_documents(texts: list[str]) -> tuple[list[list[float]], int]:
    """文档向量（带 search_document: 前缀）。"""
    return await embed_texts(texts, kind="document")


async def embed_query(text: str) -> list[float]:
    """查询向量（带 search_query: 前缀）。"""
    vectors, _ = await embed_texts([text], kind="query")
    return vectors[0]
