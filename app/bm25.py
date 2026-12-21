"""BM25 稀疏向量：tokenizer + 词频，词 id = crc32(term)。

索引与查询用同一套算法算词 id，不需要维护词表；values 里放词频，集合声明
`sparse_vectors.bm25.modifier = idf`，由 Qdrant 在查询时乘上 IDF。
"""

from __future__ import annotations

import re
import zlib

SPARSE_VECTOR_NAME = "bm25"

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+")
_CJK_RE = re.compile(r"^[\u4e00-\u9fff]+$")
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def tokenize(text: str) -> list[str]:
    """切词。

    - ASCII：连续的 [A-Za-z0-9]，先按 camelCase 拆开（setTurnPhase → set/turn/phase），
      转小写；长度 < 2 的丢弃，纯数字保留。
    - 中文：没有词边界，连续汉字段切成二元（2 字）滑动窗口；单字段保留单字。
    """
    if not text:
        return []
    spaced = _CAMEL_RE.sub(" ", text)
    tokens: list[str] = []
    for matched in _TOKEN_RE.findall(spaced):
        if _CJK_RE.match(matched):
            if len(matched) == 1:
                tokens.append(matched)
            else:
                tokens.extend(matched[i : i + 2] for i in range(len(matched) - 1))
            continue
        lower = matched.lower()
        if len(lower) >= 2 or lower.isdigit():
            tokens.append(lower)
    return tokens


def term_id(token: str) -> int:
    """词 id：crc32 的 uint32 值。"""
    return zlib.crc32(token.encode("utf-8")) & 0xFFFFFFFF


def sparse_vector(text: str) -> dict[str, list]:
    """返回 Qdrant 稀疏向量 {indices: [...], values: [...]}（indices 升序去重，values 是词频）。"""
    frequencies: dict[int, float] = {}
    for token in tokenize(text):
        tid = term_id(token)
        frequencies[tid] = frequencies.get(tid, 0.0) + 1.0
    indices = sorted(frequencies)
    return {"indices": indices, "values": [frequencies[i] for i in indices]}
