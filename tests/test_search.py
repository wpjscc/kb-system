"""检索单测：混合打分、片段截断、命中结构；检索接口的边界错误。"""

from __future__ import annotations

import asyncio

import pytest

from app import db, search


# ---------------------------------------------------------------- 打分与结构


def test_min_max_normalizes_scores():
    assert search.min_max({"a": 0.9, "b": 0.5, "c": 0.1}) == {"a": 1.0, "b": 0.5, "c": 0.0}
    assert search.min_max({}) == {}
    assert search.min_max({"a": 2.0, "b": 2.0}) == {"a": 1.0, "b": 1.0}


def test_fuse_scores_weights_dense_and_keyword():
    dense = {"a": 0.9, "b": 0.5, "c": 0.1}
    sparse = {"b": 10.0, "d": 2.0}
    fused = search.fuse_scores(dense, sparse, vector_weight=0.7)

    assert fused["a"] == pytest.approx(0.7 * 1.0)
    assert fused["b"] == pytest.approx(0.7 * 0.5 + 0.3 * 1.0)
    assert fused["c"] == pytest.approx(0.0)
    assert fused["d"] == pytest.approx(0.0)
    # 关键词那一路把 b 抬到 0.65（比只有 dense 的 c 高），dense 最高的 a 仍在前
    assert fused["b"] > fused["c"]
    assert fused["b"] == pytest.approx(0.65)
    assert fused["a"] > fused["b"]


def test_fuse_scores_only_dense_or_only_sparse():
    only_dense = search.fuse_scores({"a": 0.8, "b": 0.2}, {}, vector_weight=0.7)
    assert only_dense == {"a": pytest.approx(0.7), "b": pytest.approx(0.0)}
    only_sparse = search.fuse_scores({}, {"a": 5.0, "b": 1.0}, vector_weight=0.7)
    assert only_sparse["a"] == pytest.approx(0.3)
    assert only_sparse["b"] == pytest.approx(0.0)


def test_snippet_is_capped_at_600_chars():
    long_text = "蓝" * 2000
    snippet = search.snippet_of(long_text)
    assert len(snippet) == 600
    assert snippet.endswith("…")
    assert search.snippet_of("  短的片段  ") == "短的片段"


def test_make_hit_returns_required_fields():
    payload = {
        "kb_id": 3,
        "file": "samples/a.md",
        "content": "蓝莓协议 是内部规范",
        "line_start": 3,
        "line_end": 5,
        "kind": "text",
        "chunk_index": 0,
    }
    hit = search.make_hit(payload, 0.1234567)
    assert hit == {
        "file": "samples/a.md",
        "score": 0.123457,
        "snippet": "蓝莓协议 是内部规范",
        "line_start": 3,
        "line_end": 5,
        "kind": "text",
        "chunk_index": 0,
    }


def test_make_hit_pdf_and_docx_locations():
    pdf_hit = search.make_hit({"file": "samples/b.pdf", "content": "x", "page": 2}, 1.0)
    assert pdf_hit["page"] == 2 and "line_start" not in pdf_hit
    docx_hit = search.make_hit(
        {"file": "samples/c.docx", "content": "x", "para_start": 1, "para_end": 3}, 0.5
    )
    assert docx_hit["para_start"] == 1 and docx_hit["para_end"] == 3


# ---------------------------------------------------------------- 检索函数与接口的边界错误


def test_search_raises_for_missing_kb(data_dir):
    db.init_db()
    with pytest.raises(search.KBNotFound):
        asyncio.run(search.search(999, "蓝莓协议"))


def test_search_raises_when_kb_not_ready(kb_root):
    db.init_db()
    kb = db.create_kb("demo", str(kb_root / "demo"))
    with pytest.raises(search.KBNotReady) as excinfo:
        asyncio.run(search.search(kb["id"], "蓝莓协议"))
    assert "pending" in str(excinfo.value)


def test_search_rejects_bad_mode_empty_query_and_top_k(kb_root):
    db.init_db()
    kb = db.create_kb("demo", str(kb_root / "demo"))
    db.update_path_state(kb["path"], status="ready", files=1, chunks=1)

    with pytest.raises(search.SearchError):
        asyncio.run(search.search(kb["id"], "蓝莓协议", mode="fuzzy"))
    with pytest.raises(search.SearchError):
        asyncio.run(search.search(kb["id"], "   "))
    with pytest.raises(search.SearchError):
        asyncio.run(search.search(kb["id"], "蓝莓协议", top_k=0))
    with pytest.raises(search.SearchError):
        asyncio.run(search.search(kb["id"], "蓝莓协议", top_k=999))


def test_keyword_mode_with_no_tokens_returns_empty_without_network(kb_root):
    db.init_db()
    kb = db.create_kb("demo", str(kb_root / "demo"))
    db.update_path_state(kb["path"], status="ready", files=1, chunks=1)
    assert asyncio.run(search.search(kb["id"], "!!!", mode="keyword")) == []


def test_search_api_404_for_missing_kb(client):
    resp = client.get("/api/kbs/999999/search", params={"q": "蓝莓协议"})
    assert resp.status_code == 404
    assert "不存在" in resp.json()["detail"]


def test_search_api_409_for_not_ready_kb(client, kb_root):
    kb = client.post("/api/kbs", json={"name": "demo", "path": str(kb_root / "demo")}).json()
    resp = client.get(f"/api/kbs/{kb['id']}/search", params={"q": "蓝莓协议"})
    assert resp.status_code == 409
    assert "尚未就绪" in resp.json()["detail"]
    assert "pending" in resp.json()["detail"]


def test_search_api_400_for_bad_params(client, kb_root):
    kb = client.post("/api/kbs", json={"name": "demo", "path": str(kb_root / "demo")}).json()
    db.update_path_state(kb["path"], status="ready", files=1, chunks=1)

    bad_mode = client.get(f"/api/kbs/{kb['id']}/search", params={"q": "蓝莓协议", "mode": "fuzzy"})
    assert bad_mode.status_code == 400
    assert "mode" in bad_mode.json()["detail"]

    empty_q = client.get(f"/api/kbs/{kb['id']}/search", params={"q": "  "})
    assert empty_q.status_code == 400
    assert "查询词" in empty_q.json()["detail"]

    bad_top_k = client.get(f"/api/kbs/{kb['id']}/search", params={"q": "蓝莓协议", "top_k": 0})
    assert bad_top_k.status_code == 400


def test_search_api_502_when_dependency_unreachable(client, kb_root):
    """单测里 QDRANT_URL 指向不可达端口：ready 的库检索应给 502 而不是 500。"""
    kb = client.post("/api/kbs", json={"name": "demo", "path": str(kb_root / "demo")}).json()
    db.update_path_state(kb["path"], status="ready", files=1, chunks=3)
    resp = client.get(f"/api/kbs/{kb['id']}/search", params={"q": "蓝莓协议", "mode": "keyword"})
    assert resp.status_code == 502
    assert "依赖" in resp.json()["detail"]
