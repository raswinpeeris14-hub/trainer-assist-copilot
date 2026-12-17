import json
import logging
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.db import DB_PATH, init_db
from app.models import DoubtClusterItem, DoubtClustersResponse

logger = logging.getLogger("teaching_copilot.clustering")

DEFAULT_SIMILARITY_THRESHOLD = 0.35


@dataclass(frozen=True)
class _DoubtRecord:
    doubt_id: str
    topic: str
    raw_text: str
    batch_id: str
    submitted_at: str


def _normalize_for_similarity(text: str) -> str:
    """Normalize text for TF-IDF comparison without altering stored doubt text."""
    lowered = text.lower()
    cleaned = re.sub(r"[^a-z0-9\s]+", " ", lowered)
    return re.sub(r"\s+", " ", cleaned).strip()


def _load_doubts(db_path: Path, topic: str | None = None) -> list[_DoubtRecord]:
    init_db(db_path)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        if topic and topic.strip():
            rows = conn.execute(
                """
                SELECT doubt_id, topic, raw_text, batch_id, submitted_at
                FROM student_doubts
                WHERE LOWER(TRIM(topic)) = LOWER(TRIM(?))
                ORDER BY submitted_at ASC, doubt_id ASC
                """,
                (topic.strip(),),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT doubt_id, topic, raw_text, batch_id, submitted_at
                FROM student_doubts
                ORDER BY topic ASC, submitted_at ASC, doubt_id ASC
                """
            ).fetchall()
    finally:
        conn.close()

    return [
        _DoubtRecord(
            doubt_id=row["doubt_id"],
            topic=row["topic"],
            raw_text=row["raw_text"],
            batch_id=row["batch_id"],
            submitted_at=row["submitted_at"],
        )
        for row in rows
    ]


def _group_topic_doubts(
    topic_doubts: list[_DoubtRecord],
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> list[list[_DoubtRecord]]:
    """Group doubts within a single topic using connected components over TF-IDF similarity."""
    n = len(topic_doubts)
    if n == 0:
        return []
    if n == 1:
        return [[topic_doubts[0]]]

    normalized = [_normalize_for_similarity(d.raw_text) for d in topic_doubts]
    non_empty_indices = [i for i, text in enumerate(normalized) if text]

    adjacency: list[list[int]] = [[] for _ in range(n)]
    if len(non_empty_indices) >= 2:
        vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2))
        matrix = vectorizer.fit_transform([normalized[i] for i in non_empty_indices])
        sim_matrix = cosine_similarity(matrix)

        for local_i, global_i in enumerate(non_empty_indices):
            for local_j in range(local_i + 1, len(non_empty_indices)):
                global_j = non_empty_indices[local_j]
                if float(sim_matrix[local_i, local_j]) >= similarity_threshold:
                    adjacency[global_i].append(global_j)
                    adjacency[global_j].append(global_i)

    visited = [False] * n
    groups: list[list[_DoubtRecord]] = []

    for start in range(n):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        comp_indices: list[int] = []

        while stack:
            curr = stack.pop()
            comp_indices.append(curr)
            for nxt in adjacency[curr]:
                if not visited[nxt]:
                    visited[nxt] = True
                    stack.append(nxt)

        comp_indices.sort()
        groups.append([topic_doubts[idx] for idx in comp_indices])

    return groups


def _pick_representative_text(members: list[_DoubtRecord]) -> str:
    """Select a real doubt string from members as the cluster representative."""
    if len(members) == 1:
        return members[0].raw_text

    texts = [_normalize_for_similarity(m.raw_text) or m.raw_text.lower() for m in members]
    vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(texts)
    sim_matrix = cosine_similarity(matrix)

    best_idx = 0
    best_avg = -1.0
    for i in range(len(members)):
        others = [float(sim_matrix[i, j]) for j in range(len(members)) if j != i]
        avg_sim = sum(others) / len(others) if others else 0.0
        if avg_sim > best_avg:
            best_avg = avg_sim
            best_idx = i

    return members[best_idx].raw_text


def _persist_clusters(
    db_path: Path,
    cluster_items: list[DoubtClusterItem],
    topic_filter: str | None = None,
) -> None:
    """Rebuild doubt_clusters cleanly in SQLite from computed clusters."""
    init_db(db_path)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    try:
        with conn:
            if topic_filter and topic_filter.strip():
                conn.execute(
                    "DELETE FROM doubt_clusters WHERE LOWER(TRIM(topic)) = LOWER(TRIM(?))",
                    (topic_filter.strip(),),
                )
            else:
                conn.execute("DELETE FROM doubt_clusters")

            for item in cluster_items:
                conn.execute(
                    """
                    INSERT INTO doubt_clusters (
                        cluster_id, topic, representative_text, member_doubt_ids, member_count
                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        item.cluster_id,
                        item.topic,
                        item.representative_text,
                        json.dumps(item.member_doubt_ids, ensure_ascii=False),
                        item.member_count,
                    ),
                )
    except sqlite3.Error as exc:
        logger.error("Failed to persist doubt_clusters: %s", exc)
        raise
    finally:
        conn.close()


def get_doubt_clusters(
    topic: str | None = None,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    db_path: Path = DB_PATH,
) -> DoubtClustersResponse:
    """Compute, persist, and return doubt clusters ordered by member_count descending."""
    cleaned_topic = topic.strip() if topic and topic.strip() else None
    doubts = _load_doubts(db_path, topic=cleaned_topic)

    by_topic: dict[str, list[_DoubtRecord]] = {}
    for doubt in doubts:
        by_topic.setdefault(doubt.topic, []).append(doubt)

    raw_clusters: list[tuple[str, str, list[str]]] = []
    for topic_name, topic_doubts in by_topic.items():
        groups = _group_topic_doubts(topic_doubts, similarity_threshold=similarity_threshold)
        for group in groups:
            rep_text = _pick_representative_text(group)
            member_ids = [d.doubt_id for d in group]
            raw_clusters.append((topic_name, rep_text, member_ids))

    raw_clusters.sort(key=lambda item: (-len(item[2]), item[0].lower(), item[2][0]))

    cluster_items: list[DoubtClusterItem] = []
    for idx, (topic_name, rep_text, member_ids) in enumerate(raw_clusters, start=1):
        topic_slug = re.sub(r"[^a-z0-9]+", "-", topic_name.lower()).strip("-") or "topic"
        cluster_id = f"cl-{topic_slug}-{idx:03d}"
        cluster_items.append(
            DoubtClusterItem(
                cluster_id=cluster_id,
                topic=topic_name,
                representative_text=rep_text,
                member_doubt_ids=member_ids,
                member_count=len(member_ids),
            )
        )

    _persist_clusters(db_path, cluster_items, topic_filter=cleaned_topic)

    return DoubtClustersResponse(
        topic_filter=cleaned_topic,
        total_clusters=len(cluster_items),
        clusters=cluster_items,
    )