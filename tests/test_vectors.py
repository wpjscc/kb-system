"""BM25 稀疏向量、Qdrant 集合形状、索引点构造、嵌入前缀与批处理的单测（不联网）。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import zlib

import httpx
import pytest

from app import bm25, embed, qdrant
from app.chunker import Chunk
from app.indexer import build_points


# ---------------------------------------------------------------- BM25


def test_tokenize_english_lowercase_and_camel_case():
    assert bm25.tokenize("Hello World setTurnPhase") == ["hello", "world", "set", "turn", "phase"]


def test_tokenize_chinese_bigrams_and_single_char():
    assert bm25.tokenize("蓝莓协议") == ["蓝莓", "莓协", "协议"]
    assert bm25.tokenize("蓝 莓") == ["蓝", "莓"]


def test_tokenize_mixed_text_and_short_tokens():
    tokens = bm25.tokenize("蓝莓协议 BLUEBERRY_PROTOCOL v2 a 5")
    assert "蓝莓" in tokens and "协议" in tokens
    assert "blueberry" in tokens and "protocol" in tokens  # 下划线拆开、转小写
    assert "v2" in tokens and "5" in tokens  # 纯数字保留
    assert "a" not in tokens  # 单字母丢弃


def test_tokenize_empty_and_symbols():
    assert bm25.tokenize("") == []
    assert bm25.tokenize("!!! ??? ---") == []


def test_term_id_is_crc32_uint32():
    assert bm25.term_id("蓝莓") == zlib.crc32("蓝莓".encode("utf-8")) & 0xFFFFFFFF
    assert 0 <= bm25.term_id("blueberry") <= 0xFFFFFFFF


def test_sparse_vector_structure_and_frequencies():
    vector = bm25.sparse_vector("蓝莓 蓝莓 协议 blueberry blueberry blueberry")
    assert set(vector) == {"indices", "values"}
    assert vector["indices"] == sorted(vector["indices"])
    assert len(vector["indices"]) == len(set(vector["indices"]))  # 词 id 去重
    assert all(isinstance(v, float) and v >= 1.0 for v in vector["values"])

    blueberry_id = bm25.term_id("蓝莓")
    index = vector["indices"].index(blueberry_id)
    assert vector["values"][index] == 2.0

    english_id = bm25.term_id("blueberry")
    assert vector["values"][vector["indices"].index(english_id)] == 3.0


def test_sparse_vector_empty_text():
    assert bm25.sparse_vector("") == {"indices": [], "values": []}
    assert bm25.sparse_vector("!!!") == {"indices": [], "values": []}


# ---------------------------------------------------------------- Qdrant 形状


def test_collection_body_dense_768_cosine_and_sparse_idf():
    body = qdrant.collection_body()
    assert body["vectors"] == {"size": 768, "distance": "Cosine"}
    assert body["sparse_vectors"] == {"bm25": {"modifier": "idf"}}


def test_collection_name_is_derived_from_path():
    path = "/kb/samples"
    name = qdrant.collection_name(path)
    assert name == "kb_" + hashlib.sha1(path.encode("utf-8")).hexdigest()[:12]
    assert re.fullmatch(r"kb_[0-9a-f]{12}", name)
    # 同一路径恒定、不同路径不同
    assert qdrant.collection_name(path) == name
    assert qdrant.collection_name("/kb/samples-2") != name
    assert qdrant.collection_name("/kb/产品手册") != name
    # 不再是 kb_<id> 那种名字
    assert not re.fullmatch(r"kb_\d+", name)


def test_point_id_is_deterministic_per_file_and_chunk():
    first = qdrant.point_id("/kb/samples", "samples/a.md", 0)
    assert first == qdrant.point_id("/kb/samples", "samples/a.md", 0)
    assert first != qdrant.point_id("/kb/samples", "samples/a.md", 1)
    assert first != qdrant.point_id("/kb/samples", "samples/b.md", 0)
    assert first != qdrant.point_id("/kb/other", "samples/a.md", 0)


# ---------------------------------------------------------------- 索引点


def test_build_points_carries_payload_and_both_vectors():
    chunks = [Chunk(file="samples/a.md", content="蓝莓协议 蓝莓协议", line_start=2, line_end=4)]
    points = build_points("/kb/samples", "samples/a.md", "text", chunks, [[0.1] * 4])

    assert len(points) == 1
    point = points[0]
    assert point["id"] == qdrant.point_id("/kb/samples", "samples/a.md", 0)
    payload = point["payload"]
    assert payload["path"] == "/kb/samples"
    assert payload["file"] == "samples/a.md"
    assert payload["line_start"] == 2 and payload["line_end"] == 4
    assert payload["content"] == "蓝莓协议 蓝莓协议"
    assert payload["kind"] == "text" and payload["chunk_index"] == 0

    vector = point["vector"]
    assert vector[""] == [0.1] * 4  # 匿名 dense 向量
    assert vector["bm25"]["indices"] == bm25.sparse_vector("蓝莓协议 蓝莓协议")["indices"]


def test_build_points_pdf_and_docx_location_fields():
    pdf_chunk = Chunk(file="samples/b.pdf", content="BLUEBERRY_PROTOCOL", page=2)
    docx_chunk = Chunk(file="samples/c.docx", content="蓝莓协议", para_start=1, para_end=3)

    pdf_point = build_points("/kb/samples", "samples/b.pdf", "pdf", [pdf_chunk], [[0.0] * 4])[0]
    assert pdf_point["payload"]["page"] == 2
    assert "line_start" not in pdf_point["payload"]

    docx_point = build_points("/kb/samples", "samples/c.docx", "docx", [docx_chunk], [[0.0] * 4])[0]
    assert docx_point["payload"]["para_start"] == 1 and docx_point["payload"]["para_end"] == 3


# ---------------------------------------------------------------- 嵌入（假 HTTP）


def test_embed_prefixes():
    assert embed.with_prefix("蓝莓协议") == "search_document: 蓝莓协议"
    assert embed.with_prefix("蓝莓协议", "query") == "search_query: 蓝莓协议"


def test_embed_validate_rejects_wrong_dimension():
    with pytest.raises(embed.EmbedError):
        embed._validate([[0.1] * 3], 1)  # noqa: SLF001 - 校验函数直接测
    with pytest.raises(embed.EmbedError):
        embed._validate([], 1)  # noqa: SLF001


def test_embed_documents_batches_and_sends_prefix(monkeypatch):
    monkeypatch.setenv("OLLAMA_URL", "http://ollama.test")
    monkeypatch.setenv("EMBED_BATCH_SIZE", "2")
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append({"url": str(request.url), "body": body})
        return httpx.Response(200, json={"embeddings": [[0.5] * 768 for _ in body["input"]]})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            documents = await embed.embed_texts(["a", "b", "c"], client=client)
            query = await embed.embed_texts(["蓝莓协议"], kind="query", client=client)
            return documents, query

    (vectors, calls), (query_vectors, query_calls) = asyncio.run(run())
    assert calls == 2 and len(vectors) == 3
    assert seen[0]["url"] == "http://ollama.test/api/embed"
    assert seen[0]["body"]["model"] == "nomic-embed-text"
    assert seen[0]["body"]["input"] == ["search_document: a", "search_document: b"]
    assert seen[1]["body"]["input"] == ["search_document: c"]
    assert query_calls == 1 and len(query_vectors) == 1
    assert seen[2]["body"]["input"] == ["search_query: 蓝莓协议"]


def test_embed_reports_error_when_ollama_returns_error(monkeypatch):
    monkeypatch.setenv("OLLAMA_URL", "http://ollama.test")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="model not found")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await embed.embed_texts(["a"], client=client)

    with pytest.raises(embed.EmbedError) as excinfo:
        asyncio.run(run())
    assert "500" in str(excinfo.value)
