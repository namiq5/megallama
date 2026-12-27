"""RAG-хранилище MegaLlama: чанкинг, локальные эмбеддинги, SQLite, поиск.

Эмбеддинги считаются локально (хэширование слов + биграмм, размерность 384),
поэтому поиск по документам работает без сети, ключей и тяжёлых библиотек.
Для чётких ключевых слов и терминов этого достаточно; для смысловых запросов
качество ниже, чем у нейросетевых эмбеддингов.
"""

from __future__ import annotations

import array
import hashlib
import json
import math
import re
import sqlite3
import struct
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DIM = 384
_TOKEN_RE = re.compile(r"[\w\u0400-\u04FF\u00C0-\u024F]+", re.UNICODE)


def tokenize(text: str) -> List[str]:
    if not text:
        return []
    return [t.lower() for t in _TOKEN_RE.findall(text)]


def embed_text(text: str, dim: int = DIM) -> List[float]:
    """Локальный детерминированный эмбеддинг: мешок хэшированных слов + биграмм."""
    tokens = tokenize(text)[:4000]
    vec = [0.0] * dim
    counts: Dict[str, int] = {}
    for tok in tokens:
        counts[tok] = counts.get(tok, 0) + 1
    # Биграммы помогают различать фразы ("горячая вода" vs "вода горячая")
    bigrams: Dict[str, int] = {}
    for i in range(len(tokens) - 1):
        key = tokens[i] + " " + tokens[i + 1]
        bigrams[key] = bigrams.get(key, 0) + 1

    def add(term: str, weight: float) -> None:
        digest = hashlib.blake2b(term.encode("utf-8"), digest_size=8).digest()
        number = struct.unpack("<Q", digest)[0]
        index = number % dim
        sign = 1.0 if (number >> 33) & 1 else -1.0
        vec[index] += sign * weight

    for term, count in counts.items():
        add(term, 1.0 + math.log(count))
    for term, count in bigrams.items():
        add(term, 0.5 * (1.0 + math.log(count)))

    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0:
        vec = [v / norm for v in vec]
    return vec


def cosine(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


def pack_vector(vec: List[float]) -> bytes:
    arr = array.array("f", vec)
    return arr.tobytes()


def unpack_vector(blob: bytes) -> List[float]:
    arr = array.array("f")
    arr.frombytes(blob)
    return list(arr)


def chunk_text(text: str, size: int = 1200, overlap: int = 150) -> List[str]:
    """Режет текст по абзацам/предложениям на куски ~size символов с перекрытием."""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []
    size = max(200, int(size))
    overlap = max(0, min(int(overlap), size // 2))
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs:
        paragraphs = [text]

    chunks: List[str] = []
    current = ""
    for para in paragraphs:
        if len(para) > size:
            # Длинный абзац режем по предложениям
            sentences = re.split(r"(?<=[.!?…])\s+|\n", para)
            pieces: List[str] = []
            buf = ""
            for sentence in sentences:
                sentence = sentence.strip()
                if not sentence:
                    continue
                if buf and len(buf) + len(sentence) + 1 > size:
                    pieces.append(buf)
                    buf = ""
                if len(sentence) > size:
                    for i in range(0, len(sentence), size):
                        pieces.append(sentence[i:i + size])
                else:
                    buf = (buf + " " + sentence).strip()
            if buf:
                pieces.append(buf)
        else:
            pieces = [para]

        for piece in pieces:
            if current and len(current) + len(piece) + 2 > size:
                chunks.append(current)
                if overlap:
                    tail = current[-overlap:]
                    cut = tail.find(" ")
                    current = (tail[cut + 1:] if 0 <= cut < len(tail) - 1 else tail) + "\n\n" + piece
                else:
                    current = piece
            else:
                current = (current + "\n\n" + piece) if current else piece
    if current.strip():
        chunks.append(current.strip())
    return [c.strip() for c in chunks if c.strip()]


class RagStore:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS documents (
                        name TEXT PRIMARY KEY,
                        chars INTEGER NOT NULL DEFAULT 0,
                        chunks INTEGER NOT NULL DEFAULT 0,
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS chunks (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        doc TEXT NOT NULL,
                        idx INTEGER NOT NULL,
                        text TEXT NOT NULL,
                        dim INTEGER NOT NULL,
                        vec BLOB NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc);
                    """
                )
                conn.commit()
            finally:
                conn.close()

    # --- документы -------------------------------------------------------

    def add_document(self, name: str, text: str, chunk_chars: int = 1200,
                     overlap: int = 150) -> Dict[str, Any]:
        name = (name or "").strip()[:200] or ("doc-%d" % int(time.time()))
        name = re.sub(r"[\\/:*?\"<>|]+", "_", name)
        chunks = chunk_text(text, chunk_chars, overlap)
        if not chunks:
            raise ValueError("пустой документ")
        now = time.time()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("DELETE FROM chunks WHERE doc = ?", (name,))
                rows = []
                for idx, chunk in enumerate(chunks):
                    vec = embed_text(chunk)
                    rows.append((name, idx, chunk, len(vec), pack_vector(vec)))
                conn.executemany(
                    "INSERT INTO chunks (doc, idx, text, dim, vec) VALUES (?, ?, ?, ?, ?)", rows
                )
                conn.execute(
                    """INSERT INTO documents (name, chars, chunks, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?)
                       ON CONFLICT(name) DO UPDATE SET
                         chars = excluded.chars, chunks = excluded.chunks,
                         updated_at = excluded.updated_at""",
                    (name, len(text), len(chunks), now, now),
                )
                conn.commit()
            finally:
                conn.close()
        return {"name": name, "chars": len(text), "chunks": len(chunks)}

    def list_documents(self) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT name, chars, chunks, created_at, updated_at FROM documents ORDER BY name"
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    def delete_document(self, name: str) -> bool:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute("DELETE FROM documents WHERE name = ?", (name,))
                conn.execute("DELETE FROM chunks WHERE doc = ?", (name,))
                conn.commit()
                return cur.rowcount > 0
            finally:
                conn.close()

    def clear(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("DELETE FROM chunks")
                conn.execute("DELETE FROM documents")
                conn.commit()
            finally:
                conn.close()

    # --- поиск ------------------------------------------------------------

    def search(self, query: str, k: int = 4, min_score: float = 0.02) -> List[Dict[str, Any]]:
        qvec = embed_text(query)
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute("SELECT doc, idx, text, vec FROM chunks").fetchall()
            finally:
                conn.close()
        scored: List[Tuple[float, str, int, str]] = []
        for row in rows:
            score = cosine(qvec, unpack_vector(row["vec"]))
            if score >= min_score:
                scored.append((score, row["doc"], row["idx"], row["text"]))
        # Немного разнообразим выдачу: не более 2 кусков из одного документа
        scored.sort(key=lambda x: x[0], reverse=True)
        picked: List[Dict[str, Any]] = []
        per_doc: Dict[str, int] = {}
        for score, doc, idx, text in scored:
            if per_doc.get(doc, 0) >= 2:
                continue
            per_doc[doc] = per_doc.get(doc, 0) + 1
            picked.append({"doc": doc, "idx": idx, "score": round(score, 4), "text": text})
            if len(picked) >= max(1, k):
                break
        return picked

    def build_context(self, query: str, cfg_rag: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]]]:
        k = int(cfg_rag.get("top_k", 4))
        max_chars = int(cfg_rag.get("max_context_chars", 6000))
        hits = self.search(query, k=k)
        if not hits:
            return "", []
        parts: List[str] = []
        used = 0
        used_hits: List[Dict[str, Any]] = []
        for i, hit in enumerate(hits, 1):
            block = "[%d] Источник: %s (фрагмент #%d)\n%s" % (
                i, hit["doc"], hit["idx"], hit["text"]
            )
            if used + len(block) > max_chars:
                break
            parts.append(block)
            used += len(block)
            used_hits.append(hit)
        if not parts:
            return "", []
        header = (
            "Ниже — выдержки из личной базы документов пользователя, найденные по запросу. "
            "Опирайся на них в ответе, ссылайся на источники в формате [1], [2]. "
            "Если в выдержках нет ответа, честно скажи об этом.\n\n"
        )
        return header + "\n\n".join(parts), used_hits

    def stats(self) -> Dict[str, Any]:
        docs = self.list_documents()
        return {
            "documents": len(docs),
            "chunks": sum(int(d.get("chunks", 0)) for d in docs),
            "chars": sum(int(d.get("chars", 0)) for d in docs),
        }


def augment_messages(messages: List[Dict[str, Any]], context: str) -> List[Dict[str, Any]]:
    """Добавляет найденный контекст в системное сообщение (или создаёт его)."""
    if not context:
        return messages
    out = []
    system_added = False
    for msg in messages:
        if not isinstance(msg, dict):
            out.append(msg)
            continue
        copy_msg = dict(msg)
        if copy_msg.get("role") == "system" and not system_added:
            existing = copy_msg.get("content")
            if isinstance(existing, str):
                copy_msg["content"] = existing + "\n\n" + context
            else:
                copy_msg["content"] = context
            system_added = True
        out.append(copy_msg)
    if not system_added:
        out.insert(0, {"role": "system", "content": context})
    return out
