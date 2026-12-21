"""FastAPI 入口：/api/health、知识库 CRUD、/api/kb-paths、后台索引调度与检索调试接口。

知识库条目（kbs）只记 id/name/path；同步状态与集合名按路径存在 kb_paths 上，
指向同一路径的多个知识库共用同一份向量数据。
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from . import chat as chat_provider
from . import db, docbrowse, embed, paths as kbpaths, qdrant, search, uploads as kbuploads
from .config import get_settings
from .indexer import get_indexer
from .pathguard import PathGuardError, validate_kb_path

APP_VERSION = "0.5.0"
WEB_DIR = Path(__file__).resolve().parent.parent / "web"
log = logging.getLogger("kb.api")
# 旧规则（kb_<id>）的集合名形状；新规则是 kb_<sha1 前 12 位>
LEGACY_COLLECTION_RE = re.compile(r"^kb_\d+$")


async def _cleanup_legacy_collections() -> list[str]:
    """启动时删掉旧规则（kb_<id>）留下的集合；Qdrant 不可达时只记日志不阻塞启动。

    幂等：新规则下每个路径的集合名都在 kb_paths.collection 里，那些名字不删。
    """
    removed: list[str] = []
    try:
        keep = {state["collection"] for state in db.list_path_states()}
        async with httpx.AsyncClient(timeout=10.0) as client:
            names = await qdrant.list_collections(client)
            for name in names:
                if LEGACY_COLLECTION_RE.match(name) and name not in keep:
                    await qdrant.delete_collection(client, name)
                    removed.append(name)
        if removed:
            log.info("已清理旧规则集合: %s", removed)
    except Exception as exc:  # noqa: BLE001 - 启动清理失败不能影响服务起来
        log.warning("启动清理旧集合失败（Qdrant 不可达？）: %s", exc)
    return removed


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动即建表（幂等；旧结构顺带迁移），DATA_DIR 不存在时一并创建。
    db.init_db()
    await _cleanup_legacy_collections()
    indexer = get_indexer()
    if get_settings().indexer_enabled:
        await indexer.start()
    try:
        yield
    finally:
        await indexer.stop()


def _enqueue(path: str) -> None:
    """新建与 resync 立刻排队等后台 worker 扫；单测关了 INDEXER_ENABLED 就不排。"""
    if get_settings().indexer_enabled:
        get_indexer().enqueue(path)


def _require_kb(kb_id: int) -> dict[str, Any]:
    kb = db.get_kb(kb_id)
    if kb is None:
        raise HTTPException(status_code=404, detail="知识库不存在")
    return kb


def _kb_root_dir(kb: dict[str, Any]) -> str:
    """知识库目录的绝对路径（过路径守卫：必须在 KB_ROOT 下且是已存在的目录）。"""
    try:
        return validate_kb_path(kb["path"])
    except PathGuardError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


app = FastAPI(title="kb-system", version=APP_VERSION, lifespan=lifespan)


class KbCreate(BaseModel):
    name: str = ""
    path: str = ""


class ChatRequest(BaseModel):
    kb_id: int
    question: str = ""
    top_k: int = 6


async def _probe(url: str, timeout: float) -> bool:
    """短超时探活；任何异常（连不上/超时/状态码非 2xx）都当作不可达。"""
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(url)
        return 200 <= resp.status_code < 300
    except Exception:
        return False


def _health_payload(qdrant: bool, ollama: bool) -> dict[str, Any]:
    return {"ok": True, "qdrant": bool(qdrant), "ollama": bool(ollama)}


@app.get("/api/health")
async def health() -> dict[str, Any]:
    settings = get_settings()
    timeout = settings.probe_timeout
    qdrant_ok, ollama_ok = await asyncio.gather(
        _probe(f"{settings.qdrant_url}/collections", timeout),
        _probe(f"{settings.ollama_url}/api/tags", timeout),
    )
    return _health_payload(qdrant_ok, ollama_ok)


@app.get("/api/kbs")
def list_kbs() -> dict[str, Any]:
    items = db.list_kbs()
    return {"items": items, "total": len(items)}


@app.get("/api/kbs/{kb_id}")
def get_kb(kb_id: int) -> dict[str, Any]:
    kb = db.get_kb(kb_id)
    if kb is None:
        raise HTTPException(status_code=404, detail="知识库不存在")
    return kb


@app.post("/api/kbs", status_code=201)
def create_kb(payload: KbCreate) -> dict[str, Any]:
    """建知识库：只要求 name。

    - 不传 path（或空串）：按名字在 KB_ROOT（/kb）下建目录（重名加 -2/-3 后缀），path 就是它；
    - 传 path：过路径守卫（必须是 /kb 下已存在目录），可以和已有知识库同一个 path（共享向量库）。
    """
    name = (payload.name or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="名称不能为空")
    raw_path = (payload.path or "").strip()
    if raw_path:
        try:
            path = validate_kb_path(raw_path)
        except PathGuardError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    else:
        try:
            path = kbpaths.ensure_kb_dir(name)
        except PathGuardError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"创建知识库目录失败：{exc}") from exc
    kb = db.create_kb(name=name, path=path)
    # 新建/指向某路径即排队：该路径还没有同步过就由后台 worker 索引成 ready（同一路径只索引一次）
    _enqueue(path)
    return kb


@app.get("/api/kb-paths")
def list_kb_paths() -> dict[str, Any]:
    """列出 KB_ROOT 下的可用子目录，并标出被哪些知识库占用（供页面下拉选择）。"""
    usage = db.path_usage()
    items = [
        {"path": path, "in_use_by": usage.get(path, [])} for path in kbpaths.list_kb_dirs()
    ]
    return {"items": items, "total": len(items), "root": get_settings().kb_root}


@app.delete("/api/kbs/{kb_id}")
async def delete_kb(kb_id: int) -> dict[str, Any]:
    """只删知识库条目。

    该路径还有别的条目引用时不动 collection/数据；最后一个引用删掉时才清该路径的
    Qdrant 集合、manifest 与状态行（磁盘上的文档文件不删）。
    """
    kb = db.get_kb(kb_id)
    if kb is None:
        raise HTTPException(status_code=404, detail="知识库不存在")
    path = kb["path"]
    result = db.delete_kb(kb_id)
    if result is None:
        raise HTTPException(status_code=404, detail="知识库不存在")
    if result["orphaned"]:
        get_indexer().drop(path)
        # 清掉这个路径的 Qdrant 集合；Qdrant 不可达时不影响删库（残留集合不对外可见）
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                await qdrant.delete_collection(client, qdrant.collection_name(path))
        except Exception as exc:  # noqa: BLE001
            log.warning("删路径 %s 时清 Qdrant 集合失败: %s", path, exc)
    return {"ok": True, "id": kb_id}


@app.post("/api/kbs/{kb_id}/resync")
def resync_kb(kb_id: int) -> dict[str, Any]:
    """手动重扫：该路径状态置回 pending，并立刻排进后台索引队列。"""
    kb = db.get_kb(kb_id)
    if kb is None:
        raise HTTPException(status_code=404, detail="知识库不存在")
    path = kb["path"]
    db.reset_path_for_resync(path)
    _enqueue(path)
    updated = db.get_kb(kb_id)
    assert updated is not None
    return updated


@app.post("/api/kbs/{kb_id}/upload")
async def upload_kb_files(
    kb_id: int,
    files: list[UploadFile] | None = File(default=None, description="要上传的文件，可多选"),
) -> dict[str, Any]:
    """上传文件到该知识库自己的目录（/kb 下的一个子目录），.zip 自动解压。

    - 知识库不存在 → 404；没带文件（或字段名不是 files）→ 400；
    - 普通文件只取 basename 写到 path 目录下，同名覆盖并在结果里标 overwritten；
    - .zip 先预检全部条目再按相对目录结构解压（防 zip slip、限制文件数与解压总大小）；
    - 单文件超过 UPLOAD_MAX_BYTES → 413；写失败（只读/权限）→ 500，都是中文原因；
    - 所有文件写完把该路径置回 pending 并排队，后台 worker 自动重扫（上传不改 kb 的 path）。
    """
    kb = db.get_kb(kb_id)
    if kb is None:
        raise HTTPException(status_code=404, detail="知识库不存在")
    uploads = [item for item in (files or []) if item is not None]
    if not uploads:
        raise HTTPException(
            status_code=400,
            detail="没有收到文件：请用 multipart/form-data 的 files 字段上传至少一个文件",
        )

    path = kb["path"]
    try:
        target_dir = validate_kb_path(path)
    except PathGuardError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        results = await kbuploads.save_uploads(uploads, target_dir)
    except kbuploads.UploadError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    # 上传完自动重扫该路径：状态回到 pending，交给阶段1 的按路径 worker（syncing → ready）
    db.reset_path_for_resync(path)
    _enqueue(path)
    updated = db.get_kb(kb_id) or kb
    return {
        "ok": True,
        "kb_id": kb_id,
        "path": path,
        "files": results,
        "total": len(results),
        "resync": bool(get_settings().indexer_enabled),
        "status": updated.get("status", "pending"),
    }


@app.get("/api/kbs/{kb_id}/files")
def list_kb_files(kb_id: int) -> dict[str, Any]:
    """列出该知识库目录下的文件（递归子目录；隐藏文件/目录、排除目录、锁文件、符号链接不列）。

    每项：rel_path / name / size / mtime / supported / indexed / chunks，不参与索引时带
    skipped_reason。indexed 表示它在 kb_files manifest 里且 chunks>0；不在扩展名白名单里的
    文件也列出来（supported=false），供前端展示与删除。知识库不存在 → 404。
    """
    kb = _require_kb(kb_id)
    root = _kb_root_dir(kb)
    manifest = db.get_manifest(kb["path"])
    items = docbrowse.list_files(root, manifest, get_settings().max_file_bytes)
    return {"kb_id": kb_id, "path": kb["path"], "total": len(items), "items": items}


@app.get("/api/kbs/{kb_id}/file")
def get_kb_file(
    kb_id: int,
    path: str = Query(default="", description="知识库内的相对路径，如 notes/a.md"),
) -> dict[str, Any]:
    """文档详情 + 预览分块视图。

    - 文本/md/代码：kind=markdown|code|text，带 content 与 chunks[{index, line_start, line_end, content}]；
    - pdf：kind=pdf，带 pages[{page, text}] 与 chunks[{index, page, content}]；
    - docx：kind=docx，带 paragraphs[{index, text}] 与 chunks[{index, para_start, para_end, content}]；
    - 不参与索引 / 解析不了：kind=unsupported + 中文 reason；
    - 顶层：file(rel_path) / name / size / mtime / supported / indexed / indexed_chunks /
      truncated / chunk_count / chunks；内容超过 PREVIEW_MAX_BYTES 只返回前一部分并标 truncated=true。
    - 路径越界 400，文件（或知识库）不存在 404，path 指向目录 400。
    """
    kb = _require_kb(kb_id)
    root = _kb_root_dir(kb)
    manifest = db.get_manifest(kb["path"])
    settings = get_settings()
    try:
        detail = docbrowse.build_preview(
            root,
            path,
            manifest,
            max_bytes=settings.max_file_bytes,
            preview_max_bytes=settings.preview_max_bytes,
        )
    except docbrowse.FilePathError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except docbrowse.FileNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"kb_id": kb_id, "path": kb["path"], **detail}


@app.api_route("/api/kbs/{kb_id}/file/raw", methods=["GET", "HEAD"])
def get_kb_file_raw(
    kb_id: int,
    path: str = Query(default="", description="知识库内的相对路径，如 notes/a.md"),
) -> FileResponse:
    """原文件字节（Content-Type 按扩展名，Content-Disposition: inline，浏览器可直接打开）。

    同时接 HEAD（curl -I 只看响应头，不传正文）。
    """
    kb = _require_kb(kb_id)
    root = _kb_root_dir(kb)
    try:
        file_path, _rel = docbrowse.resolve_file(root, path)
    except docbrowse.FilePathError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except docbrowse.FileNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(
        str(file_path),
        media_type=docbrowse.content_type_for(file_path.name),
        headers={"Content-Disposition": docbrowse.inline_disposition(file_path.name)},
    )


@app.delete("/api/kbs/{kb_id}/file")
def delete_kb_file(
    kb_id: int,
    path: str = Query(default="", description="知识库内的相对路径，如 notes/a.md"),
) -> dict[str, Any]:
    """删除库目录内的单个文件，并把该路径置回 pending 重新扫描（worker 会把它的点从索引里清掉）。

    只能删文件：path 指向目录（包括库根目录）→ 400；越界 → 400；文件不存在 → 404。
    """
    kb = _require_kb(kb_id)
    root = _kb_root_dir(kb)
    try:
        file_path, rel = docbrowse.resolve_file(root, path)
    except docbrowse.FilePathError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except docbrowse.FileNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    try:
        file_path.unlink()
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"删除文件失败：{exc}") from exc

    # manifest 行留给后台 worker 按 plan.removed 清掉（它据此删 Qdrant 里的点），这里只置回 pending
    db.reset_path_for_resync(kb["path"])
    _enqueue(kb["path"])
    updated = db.get_kb(kb_id) or kb
    return {
        "ok": True,
        "kb_id": kb_id,
        "file": rel,
        "path": str(file_path),
        "resync": bool(get_settings().indexer_enabled),
        "status": updated.get("status", "pending"),
    }


@app.get("/api/kbs/{kb_id}/search")
async def search_kb(
    kb_id: int,
    q: str = Query(default="", description="查询词"),
    mode: str = Query(default="hybrid", description="hybrid | keyword | vector"),
    top_k: int = Query(default=6, description="返回条数"),
) -> dict[str, Any]:
    """检索调试接口：阶段3 的问答直接调 app.search.search()。"""
    started = time.monotonic()
    try:
        hits = await search.search(kb_id, q, top_k=top_k, mode=mode)
    except search.KBNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except search.KBNotReady as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except search.SearchError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (qdrant.QdrantError, embed.EmbedError, httpx.HTTPError) as exc:
        raise HTTPException(status_code=502, detail=f"检索依赖不可用：{exc}") from exc
    return {
        "kb_id": kb_id,
        "query": q,
        "mode": mode,
        "top_k": top_k,
        "hits": hits,
        "took_ms": int((time.monotonic() - started) * 1000),
    }


SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
    "Connection": "keep-alive",
}
NO_HIT_MESSAGE = "没在知识库里找到相关内容，无法回答这个问题。"


def sse_line(event: dict[str, Any]) -> str:
    """一条 SSE 事件：data: {json}\n\n（中文不转义，方便直接看）。"""
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def _not_ready_response(kb_id: int) -> JSONResponse:
    """409：知识库还没 ready，带当前状态与 last_error。"""
    kb = db.get_kb(kb_id) or {}
    status = kb.get("status", "unknown")
    last_error = kb.get("last_error", "")
    return JSONResponse(
        status_code=409,
        content={
            "detail": f"知识库 {kb_id} 尚未就绪，暂时不能问答（当前状态：{status}）",
            "kb_id": kb_id,
            "status": status,
            "last_error": last_error,
        },
    )


@app.post("/api/chat")
async def chat(payload: ChatRequest) -> Any:
    """问答：检索 → 带编号上下文 → 聊天模型流式 → citations（SSE）。"""
    question = (payload.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="问题不能为空")

    kb = db.get_kb(payload.kb_id)
    if kb is None:
        raise HTTPException(status_code=404, detail=f"知识库 {payload.kb_id} 不存在")
    if kb.get("status") != "ready":
        return _not_ready_response(payload.kb_id)

    # 聊天模型配置预检：deepseek 缺 key 时不发请求，直接 400 说清楚
    try:
        chat_provider.check_config()
    except chat_provider.ChatConfigError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        hits = await search.search(
            payload.kb_id,
            question,
            top_k=payload.top_k,
            mode="hybrid",
            include_content=True,
        )
    except search.KBNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except search.KBNotReady:
        return _not_ready_response(payload.kb_id)
    except search.SearchError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (qdrant.QdrantError, embed.EmbedError, httpx.HTTPError) as exc:
        raise HTTPException(status_code=502, detail=f"检索依赖不可用：{exc}") from exc

    # 检索无命中：不调模型，直接 SSE 给一条中文提示
    if not hits:
        async def empty_events() -> AsyncIterator[str]:
            yield sse_line({"type": "delta", "text": NO_HIT_MESSAGE})
            yield sse_line({"type": "citations", "citations": []})
            yield sse_line({"type": "done"})

        return StreamingResponse(empty_events(), media_type="text/event-stream", headers=SSE_HEADERS)

    messages = chat_provider.build_messages(question, hits)
    citations = chat_provider.citations_of(hits)

    async def answer_events() -> AsyncIterator[str]:
        errored = False
        try:
            async for piece in chat_provider.stream_chat(messages):
                yield sse_line({"type": "delta", "text": piece})
        except chat_provider.ChatError as exc:
            errored = True
            yield sse_line({"type": "error", "message": str(exc)})
        except Exception as exc:  # noqa: BLE001
            errored = True
            log.warning("问答流式输出异常: %s", exc)
            yield sse_line({"type": "error", "message": f"生成答案时出错：{exc}"})
        if not errored:
            yield sse_line({"type": "citations", "citations": citations})
        yield sse_line({"type": "done"})

    return StreamingResponse(answer_events(), media_type="text/event-stream", headers=SSE_HEADERS)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html", media_type="text/html")
