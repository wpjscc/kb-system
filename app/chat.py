"""聊天 provider：把检索到的片段拼成带编号的上下文，调聊天模型流式输出。

支持两种提供方（CHAT_PROVIDER，运行时从环境变量现读）：
- ollama（默认）：POST {OLLAMA_URL}/api/chat，body {model, messages, stream:true}，
  逐行解析 NDJSON 的 message.content 增量；
- deepseek：OpenAI 兼容 POST {DEEPSEEK_BASE_URL}/chat/completions，
  headers Authorization: Bearer <DEEPSEEK_API_KEY>，body {model, messages, stream:true}，
  解析 SSE 的 data: {...} 里 choices[0].delta.content（含 data: [DONE]）。
  DEEPSEEK_API_KEY 为空时不发任何请求，直接抛 ChatConfigError。
"""

from __future__ import annotations

import json
from typing import Any, AsyncIterator

import httpx

from .config import Settings, get_settings

VALID_PROVIDERS = ("ollama", "deepseek")
CHAT_TIMEOUT = 300.0

SYSTEM_PROMPT = (
    "你是一个知识库问答助手。必须遵守以下要求：\n"
    "1. 只根据用户消息里【参考资料】提供的内容回答，不要使用资料以外的知识。\n"
    "2. 如果【参考资料】不足以回答问题，就直说「在提供的资料中没有找到相关内容」，不要编造。\n"
    "3. 在答案里用 [1]、[2] 这样的编号标注引用来源，编号对应【参考资料】里的编号。\n"
    "4. 用中文回答。\n"
)


class ChatError(RuntimeError):
    """聊天模型调用失败（连不上、返回错误、返回形状不对）。"""


class ChatConfigError(ChatError):
    """配置不对（不认识的 provider、deepseek 缺 key）；这种情况下不发请求。"""


# ---------------------------------------------------------------- 上下文与提示词


def locator_of(hit: dict[str, Any]) -> str:
    """命中块的定位描述：行号范围 / 页码 / 段落范围。"""
    line_start = hit.get("line_start")
    line_end = hit.get("line_end")
    if line_start is not None and line_end is not None:
        return f"第 {line_start}-{line_end} 行"
    if "page" in hit and hit.get("page") is not None:
        return f"第 {hit['page']} 页"
    para_start = hit.get("para_start")
    para_end = hit.get("para_end")
    if para_start is not None and para_end is not None:
        return f"第 {para_start}-{para_end} 段"
    if line_start is not None:
        return f"第 {line_start} 行"
    if para_start is not None:
        return f"第 {para_start} 段"
    return ""


def build_context(hits: list[dict[str, Any]]) -> str:
    """把命中块拼成带编号的上下文：[1] file（第 a-b 行 / 第 N 页）\\n内容。"""
    blocks: list[str] = []
    for index, hit in enumerate(hits, start=1):
        locator = locator_of(hit)
        header = f"[{index}] {hit.get('file', '')}"
        if locator:
            header += f"（{locator}）"
        body = str(hit.get("content") or hit.get("snippet") or "").strip()
        blocks.append(f"{header}\n{body}")
    return "\n\n".join(blocks)


def build_messages(question: str, hits: list[dict[str, Any]]) -> list[dict[str, str]]:
    """system 提示词 + 带编号参考资料的 user 消息。"""
    context = build_context(hits)
    user = (
        f"【参考资料】\n{context}\n\n"
        f"【问题】\n{(question or '').strip()}\n\n"
        "请只根据上面的【参考资料】回答，并用 [编号] 标注引用。"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def citations_of(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """SSE citations 事件里的引用项：index / file / 定位字段 / score / snippet。"""
    items: list[dict[str, Any]] = []
    for index, hit in enumerate(hits, start=1):
        item: dict[str, Any] = {"index": index, "file": hit.get("file", "")}
        for key in ("line_start", "line_end", "page", "para_start", "para_end", "score", "snippet"):
            if key in hit:
                item[key] = hit[key]
        items.append(item)
    return items


# ---------------------------------------------------------------- 配置与请求形状


def provider_of(settings: Settings) -> str:
    provider = (settings.chat_provider or "ollama").strip().lower()
    if provider not in VALID_PROVIDERS:
        raise ChatConfigError(
            f"不支持的 CHAT_PROVIDER：{provider!r}（可选：{' / '.join(VALID_PROVIDERS)}）"
        )
    return provider


def check_config(settings: Settings | None = None) -> str:
    """预检配置并返回要用的 provider；deepseek 缺 key 时直接抛 ChatConfigError（不发请求）。"""
    settings = settings or get_settings()
    provider = provider_of(settings)
    if provider == "deepseek" and not settings.deepseek_api_key:
        raise ChatConfigError(
            "未配置 DEEPSEEK_API_KEY：CHAT_PROVIDER=deepseek 需要先设置环境变量 "
            "DEEPSEEK_API_KEY（并重启服务）后再使用；本次没有向 deepseek 发请求"
        )
    return provider


def ollama_request(settings: Settings, messages: list[dict[str, str]]) -> tuple[str, dict[str, str], dict[str, Any]]:
    """ollama /api/chat 的 URL、headers、body。"""
    url = f"{settings.ollama_url}/api/chat"
    headers = {"Content-Type": "application/json"}
    payload = {"model": settings.chat_model, "messages": messages, "stream": True}
    return url, headers, payload


def deepseek_request(settings: Settings, messages: list[dict[str, str]]) -> tuple[str, dict[str, str], dict[str, Any]]:
    """deepseek（OpenAI 兼容）/chat/completions 的 URL、headers、body。"""
    url = f"{settings.deepseek_base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.deepseek_api_key}",
        "Content-Type": "application/json",
    }
    payload = {"model": settings.deepseek_model, "messages": messages, "stream": True}
    return url, headers, payload


# ---------------------------------------------------------------- 流式解析


def deepseek_delta(line: str) -> tuple[str, bool]:
    """解析一行 deepseek SSE：返回 (增量文本, 是否遇到 [DONE])。"""
    raw = (line or "").strip()
    if not raw or not raw.startswith("data:"):
        return "", False
    payload = raw[len("data:") :].strip()
    if payload == "[DONE]":
        return "", True
    try:
        obj = json.loads(payload)
    except ValueError as exc:
        raise ChatError(f"deepseek 流式返回不是合法 JSON：{payload[:200]}") from exc
    choices = obj.get("choices") or []
    if not choices:
        return "", False
    delta = choices[0].get("delta") or {}
    content = delta.get("content")
    return (content or ""), False


def ollama_delta(line: str) -> tuple[str, bool]:
    """解析一行 ollama NDJSON：返回 (增量文本, 是否 done)。"""
    raw = (line or "").strip()
    if not raw:
        return "", False
    try:
        obj = json.loads(raw)
    except ValueError as exc:
        raise ChatError(f"ollama 流式返回不是合法 JSON：{raw[:200]}") from exc
    if obj.get("error"):
        raise ChatError(f"ollama 返回错误：{obj['error']}")
    message = obj.get("message") or {}
    content = message.get("content") or ""
    return content, bool(obj.get("done"))


def make_client(timeout: float = CHAT_TIMEOUT) -> httpx.AsyncClient:
    """单测里会替换这个工厂，用 httpx.MockTransport 造假的 httpx 客户端。"""
    return httpx.AsyncClient(timeout=timeout)


async def _iter_lines(
    http: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    provider: str,
) -> AsyncIterator[str]:
    try:
        async with http.stream("POST", url, headers=headers, json=payload) as resp:
            if resp.status_code >= 400:
                body = await resp.aread()
                text = body.decode("utf-8", "replace").strip()
                raise ChatError(f"{provider} 接口返回 {resp.status_code}：{text[:300]}")
            async for line in resp.aiter_lines():
                yield line
    except httpx.HTTPError as exc:
        raise ChatError(f"连不上 {provider} 接口（{url}）：{exc}") from exc


async def stream_chat(
    messages: list[dict[str, str]],
    *,
    client: httpx.AsyncClient | None = None,
    settings: Settings | None = None,
) -> AsyncIterator[str]:
    """调聊天模型，逐段产出文本增量。配置不对时在发请求前就抛 ChatConfigError。"""
    settings = settings or get_settings()
    provider = check_config(settings)
    if provider == "deepseek":
        url, headers, payload = deepseek_request(settings, messages)
        parse_line = deepseek_delta
    else:
        url, headers, payload = ollama_request(settings, messages)
        parse_line = ollama_delta

    own_client = client is None
    http = client or make_client()
    try:
        async for line in _iter_lines(http, url, headers, payload, provider):
            text, finished = parse_line(line)
            if text:
                yield text
            if finished:
                break
    finally:
        if own_client:
            await http.aclose()
