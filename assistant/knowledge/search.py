"""Hybrid search: vector search (NumPy, cosine) + FTS5 full text, combined by Reciprocal Rank Fusion. No reranker
yet -- hybrid search alone is enough for a single person to start with.

Stage 1 has to be broad, not precise -- vector search alone fails on proper names/technical terms, FTS5 fills
exactly that gap. The permission filter (project ids) and the model filter (embedding model) sit in the SQL WHERE
clause, not as a post-filter in Python."""
import re
import sqlite3
from dataclasses import dataclass

import numpy as np

from assistant.knowledge.index import DocChunk, get_chunk
from assistant.media_client import MediaClient

RRF_K = 60
DEFAULT_CANDIDATES = 40


@dataclass(frozen=True)
class Hit:
    chunk: DocChunk
    fusion_score: float


async def search(
    conn: sqlite3.Connection,
    media: MediaClient,
    question: str,
    project_ids: list[str],
    embed_model: str,
    max_hits: int = 10,
    candidates: int = DEFAULT_CANDIDATES,
) -> list[Hit]:
    if not project_ids:
        return []

    vector_rank = await _vector_search(conn, media, question, project_ids, embed_model, candidates)
    text_rank = _fts_search(conn, question, project_ids, embed_model, candidates)

    fusion = _reciprocal_rank_fusion([vector_rank, text_rank])
    best = sorted(fusion.items(), key=lambda kv: -kv[1])[:max_hits]

    hits = []
    for chunk_id, score in best:
        chunk = get_chunk(conn, chunk_id)
        if chunk:
            hits.append(Hit(chunk=chunk, fusion_score=score))
    return hits


async def _vector_search(
    conn: sqlite3.Connection,
    media: MediaClient,
    question: str,
    project_ids: list[str],
    embed_model: str,
    k: int,
) -> list[str]:
    placeholders = ",".join("?" * len(project_ids))
    rows = conn.execute(
        f"""
        SELECT dc.id, dc.embedding FROM doc_chunks dc
        JOIN files f ON f.id = dc.file_id
        WHERE f.project_id IN ({placeholders}) AND dc.embedding_model = ?
        """,
        (*project_ids, embed_model),
    ).fetchall()
    if not rows:
        return []

    question_vector = np.array(await media.embed(question), dtype=np.float32)
    ids = [row["id"] for row in rows]
    matrix = np.stack([np.frombuffer(row["embedding"], dtype=np.float32) for row in rows])
    similarities = _cosine(question_vector, matrix)
    rank = np.argsort(-similarities)[:k]
    return [ids[i] for i in rank]


def _cosine(question: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    question_norm = question / (np.linalg.norm(question) + 1e-10)
    matrix_norm = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-10)
    return matrix_norm @ question_norm


def _fts_search(
    conn: sqlite3.Connection, question: str, project_ids: list[str], embed_model: str, k: int
) -> list[str]:
    query = _fts_query(question)
    if not query:
        return []
    placeholders = ",".join("?" * len(project_ids))
    rows = conn.execute(
        f"""
        SELECT fts.chunk_id AS id FROM doc_chunks_fts fts
        JOIN doc_chunks dc ON dc.id = fts.chunk_id
        JOIN files f ON f.id = dc.file_id
        WHERE doc_chunks_fts MATCH ? AND f.project_id IN ({placeholders}) AND dc.embedding_model = ?
        ORDER BY rank
        LIMIT ?
        """,
        (query, *project_ids, embed_model, k),
    ).fetchall()
    return [row["id"] for row in rows]


def _fts_query(question: str) -> str:
    words = re.findall(r"\w+", question)
    return " OR ".join(f'"{w}"' for w in words)


def _reciprocal_rank_fusion(rankings: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank + 1)
    return scores
