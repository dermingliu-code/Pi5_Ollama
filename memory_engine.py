"""
===========================================================================
 檔案名稱: memory_engine.py
 Author: Dr. Liu
 用途: AiStation Local Pro 輕量級學習引擎 (長期記憶 + 語音糾錯 + 個人知識庫 RAG)
===========================================================================
"""

import os
import re
import glob
import time
import sqlite3
import threading
from contextlib import contextmanager

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.environ.get("MEMORY_DB_PATH", os.path.join(BASE_DIR, "data", "memory.db")).strip()
KNOWLEDGE_DIR = os.environ.get("KNOWLEDGE_DIR", os.path.join(BASE_DIR, "knowledge")).strip()

_db_lock = threading.Lock()
_STOP_RE = re.compile(r"(請問|幫我|請|一下|什麼|甚麼|多少|哪裡|怎麼|如何|是不是|有沒有|的|了|嗎|呢|啊|[？?。，,!！:：;；\s])")


@contextmanager
def _connect():
    os.makedirs(os.path.dirname(os.path.abspath(DB_PATH)), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=5.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _norm(text: str) -> str:
    return _STOP_RE.sub("", (text or "").strip().lower())


def _bigrams(text: str) -> set:
    t = _norm(text)
    if len(t) <= 1:
        return {t} if t else set()
    grams = {t[i:i + 2] for i in range(len(t) - 1)}
    grams.update(re.findall(r"[a-z0-9_]+", (text or "").lower()))
    return grams


def _score_match(query: str, target: str) -> float:
    q_norm = _norm(query)
    t_norm = _norm(target)
    if not q_norm or not t_norm:
        return 0.0
    if q_norm in t_norm:
        return 1.0
    q_bi = _bigrams(query)
    t_bi = _bigrams(target)
    if not q_bi or not t_bi:
        return 0.0
    return len(q_bi & t_bi) / max(1, len(q_bi))


def init_db():
    with _db_lock, _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS corrections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                q_norm TEXT UNIQUE NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS knowledge_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                content TEXT NOT NULL,
                mtime REAL NOT NULL
            );
            """
        )


def add_memory(content: str) -> bool:
    clean = (content or "").strip()
    if not clean:
        return False
    init_db()
    with _db_lock, _connect() as conn:
        exists = conn.execute("SELECT 1 FROM memories WHERE content = ?", (clean,)).fetchone()
        if not exists:
            conn.execute("INSERT INTO memories (content, created_at) VALUES (?, ?)", (clean, time.time()))
    return True


def search_memories(query: str, limit: int = 2, min_score: float = 0.28) -> list:
    init_db()
    with _db_lock, _connect() as conn:
        rows = conn.execute("SELECT content FROM memories ORDER BY id DESC LIMIT 300").fetchall()
    scored = []
    for r in rows:
        sc = _score_match(query, r["content"])
        if sc >= min_score:
            scored.append((sc, r["content"]))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:limit]]


def add_correction(question: str, answer: str) -> bool:
    q_norm = _norm(question)
    ans = (answer or "").strip()
    if not q_norm or not ans:
        return False
    init_db()
    with _db_lock, _connect() as conn:
        conn.execute(
            """
            INSERT INTO corrections (q_norm, question, answer, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(q_norm) DO UPDATE SET
                question=excluded.question, answer=excluded.answer, updated_at=excluded.updated_at
            """,
            (q_norm, question.strip(), ans, time.time()),
        )
    return True


def find_correction(question: str, min_score: float = 0.72):
    q_norm = _norm(question)
    if not q_norm:
        return None
    init_db()
    with _db_lock, _connect() as conn:
        exact = conn.execute("SELECT answer FROM corrections WHERE q_norm = ?", (q_norm,)).fetchone()
        if exact:
            return exact["answer"]
        rows = conn.execute("SELECT question, answer FROM corrections ORDER BY updated_at DESC LIMIT 200").fetchall()
    best_sc, best_ans = 0.0, None
    for r in rows:
        sc = _score_match(question, r["question"])
        if sc > best_sc:
            best_sc, best_ans = sc, r["answer"]
    return best_ans if best_sc >= min_score else None


def _split_chunks(text: str, max_len: int = 160) -> list:
    chunks = []
    for para in re.split(r"\n{2,}", text or ""):
        clean = re.sub(r"\s+", " ", para).strip()
        if not clean:
            continue
        while len(clean) > max_len:
            cut = max(clean.rfind("。", 0, max_len), clean.rfind("；", 0, max_len), clean.rfind(" ", 0, max_len))
            if cut < 40:
                cut = max_len
            chunks.append(clean[:cut + 1].strip())
            clean = clean[cut + 1:].strip()
        if clean:
            chunks.append(clean)
    return chunks


def reindex_knowledge() -> tuple:
    init_db()
    os.makedirs(KNOWLEDGE_DIR, exist_ok=True)
    files = sorted(
        glob.glob(os.path.join(KNOWLEDGE_DIR, "**", "*.md"), recursive=True)
        + glob.glob(os.path.join(KNOWLEDGE_DIR, "**", "*.txt"), recursive=True)
    )
    all_rows = []
    for fp in files:
        try:
            rel = os.path.relpath(fp, KNOWLEDGE_DIR)
            mtime = os.path.getmtime(fp)
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                raw = f.read()
            for ck in _split_chunks(raw, max_len=160):
                all_rows.append((rel, ck, mtime))
        except Exception:
            continue

    with _db_lock, _connect() as conn:
        conn.execute("DELETE FROM knowledge_chunks")
        if all_rows:
            conn.executemany(
                "INSERT INTO knowledge_chunks (source, content, mtime) VALUES (?, ?, ?)",
                all_rows,
            )
    return len(files), len(all_rows)


def search_knowledge(query: str, limit: int = 2, min_score: float = 0.25) -> list:
    init_db()
    with _db_lock, _connect() as conn:
        rows = conn.execute("SELECT source, content FROM knowledge_chunks").fetchall()
    scored = []
    for r in rows:
        sc = _score_match(query, f"{r['source']} {r['content']}")
        if sc >= min_score:
            scored.append((sc, r["source"], r["content"]))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [(src, cnt) for _, src, cnt in scored[:limit]]


def build_context_snippet(query: str, max_chars: int = 180) -> str:
    parts = []
    mems = search_memories(query, limit=2)
    if mems:
        parts.append("個人記憶：" + "；".join(mems))
    docs = search_knowledge(query, limit=1)
    if docs:
        src, cnt = docs[0]
        parts.append(f"知識庫({src})：{cnt}")
    out = "\n".join(parts).strip()
    return out[:max_chars] if out else ""


if __name__ == "__main__":
    init_db()
    f_cnt, c_cnt = reindex_knowledge()
    print(f"DB={DB_PATH} | 知識庫目錄={KNOWLEDGE_DIR}")
    print(f"知識庫索引完成: {f_cnt} 個檔案, {c_cnt} 個切片")
