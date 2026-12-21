"""问答链路单测：上下文拼装、deepseek/ollama 请求形状与流式解析、缺 key 报错、
API 边界（kb 不存在 / 未 ready / 无命中）与 SSE 事件序列。全部用 httpx.MockTransport 假 HTTP。"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Callable

import httpx
import pytest

from app import chat, db, search

SAMPLE_HITS = [
    {
        "file": "blueberry-protocol.md",
        "score": 0.9,
        "snippet": "蓝莓协议 v2.3 自 2025 年 3 月 1 日起执行…",
        "line_start": 1,
        "line_end": 49,
        "content": "蓝莓协议在 2025 年第二季度做过一次试点，参与部门为数据平台组与安全合规岗。",
    },
    {
        "file": "blueberry-report.pdf",
        "score": 0.5,
        "snippet": "pdf 片段",
        "page": 2,
        "content": "报告第 2 页内容",
    },
    {
        "file": "blueberry-supplement.docx",
        "score": 0.3,
        "snippet": "docx 片段",
        "para_start": 1,
        "para_end": 7,
        "content": "docx 段落内容",
    },
]


def parse_sse(text: str) -> list[dict[str, Any]]:
    """把 SSE 文本解析成事件对象列表。"""
    events: list[dict[str, Any]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or not line.startswith("data:"):
            continue
        events.append(json.loads(line[len("data:") :].strip()))
    return events


def collect(messages: list[dict[str, str]], handler: Callable[[httpx.Request], httpx.Response]) -> list[str]:
    """用假 HTTP 跑一次 stream_chat，把文本增量收成列表。"""

    async def run() -> list[str]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            return [piece async for piece in chat.stream_chat(messages, client=http)]

    return asyncio.run(run())


def sse_response(*chunks: str, done: bool = True) -> Callable[[httpx.Request], httpx.Response]:
    """deepseek 风格 SSE 响应：多分片 + [DONE]。"""

    def handler(request: httpx.Request) -> httpx.Response:
        parts = [f"data: {json.dumps({'choices': [{'delta': {'content': text}}]}, ensure_ascii=False)}\n\n" for text in chunks]
        if done:
            parts.append("data: [DONE]\n\n")
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content="".join(parts).encode("utf-8"))

    return handler


def ollama_response(*chunks: str) -> Callable[[httpx.Request], httpx.Response]:
    """ollama 风格 NDJSON 响应：多个 message.content + 末尾 done。"""

    def handler(request: httpx.Request) -> httpx.Response:
        parts = []
        for text in chunks:
            parts.append(json.dumps({"model": "qwen2.5:7b", "message": {"role": "assistant", "content": text}, "done": False}, ensure_ascii=False) + "\n")
        parts.append("\n")
        parts.append(json.dumps({"model": "qwen2.5:7b", "message": {"role": "assistant", "content": ""}, "done": True}, ensure_ascii=False) + "\n")
        return httpx.Response(200, content="".join(parts).encode("utf-8"))

    return handler


# ---------------------------------------------------------------- 上下文与引用


def test_build_context_numbers_hits_with_locators():
    context = chat.build_context(SAMPLE_HITS)
    assert "[1] blueberry-protocol.md（第 1-49 行）" in context
    assert "[2] blueberry-report.pdf（第 2 页）" in context
    assert "[3] blueberry-supplement.docx（第 1-7 段）" in context
    # 有 content 时用块全文（不能用被截断的 snippet）
    assert "2025 年第二季度做过一次试点" in context
    assert context.count("[") >= 3


def test_build_context_falls_back_to_snippet():
    hit = {"file": "a.md", "snippet": "只有片段", "line_start": 3}
    assert chat.build_context([hit]) == "[1] a.md（第 3 行）\n只有片段"


def test_build_messages_has_system_prompt_and_context():
    messages = chat.build_messages("蓝莓协议的试点范围是什么？", SAMPLE_HITS)
    assert [m["role"] for m in messages] == ["system", "user"]
    system = messages[0]["content"]
    assert "只根据" in system and "没有找到" in system and "[1]" in system and "中文" in system
    user = messages[1]["content"]
    assert "【参考资料】" in user and "[1] blueberry-protocol.md" in user
    assert "2025 年第二季度做过一次试点" in user
    assert "蓝莓协议的试点范围是什么？" in user


def test_citations_of_keeps_index_file_locator_score_snippet():
    citations = chat.citations_of(SAMPLE_HITS)
    assert [c["index"] for c in citations] == [1, 2, 3]
    assert citations[0]["file"] == "blueberry-protocol.md"
    assert citations[0]["line_start"] == 1 and citations[0]["line_end"] == 49
    assert citations[0]["score"] == 0.9 and citations[0]["snippet"].startswith("蓝莓协议 v2.3")
    assert citations[1]["page"] == 2
    assert citations[2]["para_start"] == 1 and citations[2]["para_end"] == 7
    # 没有泄露内部用的全文 content
    assert "content" not in citations[0]


# ---------------------------------------------------------------- deepseek


def test_deepseek_request_shape_and_stream_parsing(monkeypatch):
    monkeypatch.setenv("CHAT_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-123")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "http://ds.local/v1/")  # 末尾斜杠应被去掉
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-chat")
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["method"] = request.method
        seen["url"] = str(request.url)
        seen["headers"] = dict(request.headers)
        seen["body"] = json.loads(request.content.decode("utf-8"))
        return sse_response("蓝莓协议", "的试点", "在 2025 年第二季度。")(request)

    messages = chat.build_messages("蓝莓协议的试点时间和范围是什么？", SAMPLE_HITS)
    pieces = collect(messages, handler)

    assert pieces == ["蓝莓协议", "的试点", "在 2025 年第二季度。"]
    assert seen["method"] == "POST"
    assert seen["url"] == "http://ds.local/v1/chat/completions"
    assert seen["headers"]["authorization"] == "Bearer sk-test-123"
    assert seen["headers"]["content-type"].startswith("application/json")
    body = seen["body"]
    assert body["model"] == "deepseek-chat"
    assert body["stream"] is True
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert "只根据" in body["messages"][0]["content"]
    assert "[1] blueberry-protocol.md" in body["messages"][1]["content"]
    assert "2025 年第二季度做过一次试点" in body["messages"][1]["content"]
    assert "蓝莓协议的试点时间和范围是什么？" in body["messages"][1]["content"]


def test_deepseek_default_url_and_model(monkeypatch):
    monkeypatch.setenv("CHAT_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.delenv("DEEPSEEK_BASE_URL", raising=False)
    monkeypatch.delenv("DEEPSEEK_MODEL", raising=False)
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content.decode("utf-8"))
        return sse_response("ok")(request)

    assert collect([{"role": "user", "content": "hi"}], handler) == ["ok"]
    assert seen["url"] == "https://api.deepseek.com/chat/completions"
    assert seen["body"]["model"] == "deepseek-chat"


def test_deepseek_handles_done_and_ignores_non_data_lines(monkeypatch):
    monkeypatch.setenv("CHAT_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")

    def handler(request: httpx.Request) -> httpx.Response:
        payload = (
            ": keep-alive\n\n"
            'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"甲"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"乙"}}]}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, content=payload.encode("utf-8"))

    assert collect([{"role": "user", "content": "hi"}], handler) == ["甲", "乙"]


def test_deepseek_missing_api_key_raises_without_any_request(monkeypatch):
    monkeypatch.setenv("CHAT_PROVIDER", "deepseek")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, content=b"data: [DONE]\n\n")

    async def run() -> list[str]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            return [piece async for piece in chat.stream_chat([{"role": "user", "content": "hi"}], client=http)]

    with pytest.raises(chat.ChatConfigError) as excinfo:
        asyncio.run(run())
    assert "未配置 DEEPSEEK_API_KEY" in str(excinfo.value)
    assert calls["n"] == 0  # 不得发任何请求

    with pytest.raises(chat.ChatConfigError):
        chat.check_config()


def test_deepseek_empty_string_key_also_rejected(monkeypatch):
    monkeypatch.setenv("CHAT_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "   ")
    with pytest.raises(chat.ChatConfigError) as excinfo:
        chat.check_config()
    assert "DEEPSEEK_API_KEY" in str(excinfo.value)


def test_unsupported_provider_raises(monkeypatch):
    monkeypatch.setenv("CHAT_PROVIDER", "openai")
    with pytest.raises(chat.ChatConfigError) as excinfo:
        chat.check_config()
    assert "CHAT_PROVIDER" in str(excinfo.value)


# ---------------------------------------------------------------- ollama


def test_ollama_request_shape_and_ndjson_parsing(monkeypatch):
    monkeypatch.setenv("CHAT_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_URL", "http://ollama.local:11434/")
    monkeypatch.setenv("CHAT_MODEL", "qwen2.5:7b")
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content.decode("utf-8"))
        return ollama_response("蓝莓", "协议", "回答")(request)

    messages = chat.build_messages("试点时间？", SAMPLE_HITS)
    pieces = collect(messages, handler)

    assert pieces == ["蓝莓", "协议", "回答"]
    assert seen["url"] == "http://ollama.local:11434/api/chat"
    assert seen["body"]["model"] == "qwen2.5:7b"
    assert seen["body"]["stream"] is True
    assert seen["body"]["messages"] == messages


def test_ollama_error_line_raises_chat_error(monkeypatch):
    monkeypatch.setenv("CHAT_PROVIDER", "ollama")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b'{"error":"model not found"}\n')

    with pytest.raises(chat.ChatError) as excinfo:
        collect([{"role": "user", "content": "hi"}], handler)
    assert "model not found" in str(excinfo.value)


def test_http_error_status_and_connect_failure_become_chat_error(monkeypatch):
    monkeypatch.setenv("CHAT_PROVIDER", "ollama")

    def status_502(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, content=b"bad gateway")

    with pytest.raises(chat.ChatError) as excinfo:
        collect([{"role": "user", "content": "hi"}], status_502)
    assert "502" in str(excinfo.value)

    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    with pytest.raises(chat.ChatError) as excinfo2:
        collect([{"role": "user", "content": "hi"}], boom)
    assert "连不上" in str(excinfo2.value)


# ---------------------------------------------------------------- API 边界与 SSE 序列


def _ready_kb(client, kb_root) -> int:
    """在临时 KB_ROOT 里建一个 ready 的知识库，返回 id。"""
    kb = client.post("/api/kbs", json={"name": "demo", "path": str(kb_root / "demo")}).json()
    db.update_path_state(kb["path"], status="ready", files=1, chunks=1)
    return int(kb["id"])


def _patch_search(monkeypatch, hits: list[dict[str, Any]]) -> dict[str, Any]:
    """替换检索函数，记录调用参数。"""
    recorded: dict[str, Any] = {}

    async def fake_search(kb_id: int, query: str, top_k: int = 6, mode: str = "hybrid", **kwargs: Any):
        recorded.update({"kb_id": kb_id, "query": query, "top_k": top_k, "mode": mode, **kwargs})
        return hits

    monkeypatch.setattr(search, "search", fake_search)
    return recorded


def _patch_http(monkeypatch, handler: Callable[[httpx.Request], httpx.Response]) -> None:
    monkeypatch.setattr(chat, "make_client", lambda *a, **k: httpx.AsyncClient(transport=httpx.MockTransport(handler)))


def test_chat_api_404_for_missing_kb(client):
    resp = client.post("/api/chat", json={"kb_id": 999999, "question": "蓝莓协议"})
    assert resp.status_code == 404
    assert "不存在" in resp.json()["detail"]


def test_chat_api_400_for_empty_question(client, kb_root):
    kb_id = _ready_kb(client, kb_root)
    resp = client.post("/api/chat", json={"kb_id": kb_id, "question": "   "})
    assert resp.status_code == 400
    assert "问题" in resp.json()["detail"]


def test_chat_api_409_for_pending_kb_with_status_and_last_error(client, kb_root):
    kb = client.post("/api/kbs", json={"name": "demo", "path": str(kb_root / "demo")}).json()
    resp = client.post("/api/chat", json={"kb_id": kb["id"], "question": "蓝莓协议"})
    assert resp.status_code == 409
    body = resp.json()
    assert "尚未就绪" in body["detail"] and "pending" in body["detail"]
    assert body["status"] == "pending"
    assert body["last_error"] == ""

    db.update_path_state(kb["path"], status="failed", last_error="RuntimeError: 知识库目录不存在")
    failed = client.post("/api/chat", json={"kb_id": kb["id"], "question": "蓝莓协议"})
    assert failed.status_code == 409
    assert failed.json()["status"] == "failed"
    assert failed.json()["last_error"] == "RuntimeError: 知识库目录不存在"
    assert "failed" in failed.json()["detail"]


def test_chat_api_no_hits_returns_prompt_without_calling_model(client, kb_root, monkeypatch):
    kb_id = _ready_kb(client, kb_root)
    recorded = _patch_search(monkeypatch, [])

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("检索无命中时不应该调模型")

    _patch_http(monkeypatch, handler)
    resp = client.post("/api/chat", json={"kb_id": kb_id, "question": "量子计算"})

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(resp.text)
    assert [e["type"] for e in events] == ["delta", "citations", "done"]
    assert "没在知识库里找到相关内容" in events[0]["text"]
    assert events[1]["citations"] == []
    assert recorded["kb_id"] == kb_id and recorded["mode"] == "hybrid" and recorded["top_k"] == 6


def test_chat_api_sse_sequence_deepseek(client, kb_root, monkeypatch):
    kb_id = _ready_kb(client, kb_root)
    recorded = _patch_search(monkeypatch, SAMPLE_HITS)
    monkeypatch.setenv("CHAT_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content.decode("utf-8"))
        return sse_response("试点时间", "是 2025 年第二季度", "。")(request)

    _patch_http(monkeypatch, handler)
    resp = client.post("/api/chat", json={"kb_id": kb_id, "question": "蓝莓协议的试点时间是什么？"})

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(resp.text)
    assert [e["type"] for e in events] == ["delta", "delta", "delta", "citations", "done"]
    answer = "".join(e["text"] for e in events if e["type"] == "delta")
    assert answer == "试点时间是 2025 年第二季度。"
    citations = events[-2]["citations"]
    assert citations[0]["index"] == 1
    assert citations[0]["file"] == "blueberry-protocol.md"
    assert citations[0]["line_start"] == 1 and citations[0]["line_end"] == 49
    assert citations[0]["snippet"].startswith("蓝莓协议 v2.3")
    assert citations[1]["page"] == 2
    assert citations[2]["para_start"] == 1 and citations[2]["para_end"] == 7
    # 只按传入的 kb_id 检索，用的固定 hybrid 与默认 top_k=6
    assert recorded == {"kb_id": kb_id, "query": "蓝莓协议的试点时间是什么？", "top_k": 6, "mode": "hybrid", "include_content": True}
    assert seen["url"] == "https://api.deepseek.com/chat/completions"
    assert "[1] blueberry-protocol.md" in seen["body"]["messages"][1]["content"]


def test_chat_api_sse_sequence_ollama_default_provider(client, kb_root, monkeypatch):
    kb_id = _ready_kb(client, kb_root)
    _patch_search(monkeypatch, SAMPLE_HITS)
    monkeypatch.delenv("CHAT_PROVIDER", raising=False)  # 默认应为 ollama
    monkeypatch.setenv("OLLAMA_URL", "http://ollama.local:11434")
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content.decode("utf-8"))
        return ollama_response("试点", "范围")(request)

    _patch_http(monkeypatch, handler)
    resp = client.post("/api/chat", json={"kb_id": kb_id, "question": "试点范围？", "top_k": 2})

    events = parse_sse(resp.text)
    assert [e["type"] for e in events] == ["delta", "delta", "citations", "done"]
    assert "".join(e["text"] for e in events[:2]) == "试点范围"
    assert seen["url"] == "http://ollama.local:11434/api/chat"
    assert seen["body"]["model"] == "qwen2.5:7b" and seen["body"]["stream"] is True


def test_chat_api_400_when_deepseek_key_missing(client, kb_root, monkeypatch):
    kb_id = _ready_kb(client, kb_root)
    recorded = _patch_search(monkeypatch, SAMPLE_HITS)
    monkeypatch.setenv("CHAT_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("缺 key 时不应发任何请求")

    _patch_http(monkeypatch, handler)
    resp = client.post("/api/chat", json={"kb_id": kb_id, "question": "蓝莓协议"})

    assert resp.status_code == 400
    assert "未配置 DEEPSEEK_API_KEY" in resp.json()["detail"]
    # 预检在检索之前就拦下
    assert recorded == {}


def test_chat_api_emits_error_event_when_model_fails(client, kb_root, monkeypatch):
    kb_id = _ready_kb(client, kb_root)
    _patch_search(monkeypatch, SAMPLE_HITS)
    monkeypatch.setenv("CHAT_PROVIDER", "ollama")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, content=b'{"error":"boom"}')

    _patch_http(monkeypatch, handler)
    resp = client.post("/api/chat", json={"kb_id": kb_id, "question": "蓝莓协议"})

    assert resp.status_code == 200
    events = parse_sse(resp.text)
    assert [e["type"] for e in events] == ["error", "done"]
    assert "500" in events[0]["message"]


def test_chat_api_502_when_search_dependency_unreachable(client, kb_root):
    """不 patch 检索：ready 的库走真实检索，QDRANT_URL 指向不可达端口 → 502 而不是 500。"""
    kb_id = _ready_kb(client, kb_root)
    resp = client.post("/api/chat", json={"kb_id": kb_id, "question": "蓝莓协议"})
    assert resp.status_code == 502
    assert "检索依赖不可用" in resp.json()["detail"]
