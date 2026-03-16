"""Deduplication — removes near-duplicate trajectories using embedding similarity."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from agentchaos.models import Trajectory
from agentchaos.recorder import ShardWriter, read_all_shards

logger = logging.getLogger(__name__)


def _trajectory_to_text(traj: Trajectory) -> str:
    """Convert a trajectory to a single text string for embedding."""
    actions = " -> ".join(s.action for s in traj.trajectory)
    return f"{traj.task} | {actions} | {traj.final_answer[:200]}"


def deduplicate(
    input_dir: str | Path,
    output_dir: str | Path,
    similarity_threshold: float = 0.95,
    shard_size: int = 10_000,
    batch_size: int = 1_000,
) -> int:
    """Remove near-duplicate trajectories using sentence-transformer embeddings + FAISS.

    Returns the count of kept (unique) trajectories.
    """
    # Lazy imports — these are heavy
    import faiss
    from sentence_transformers import SentenceTransformer

    logger.info("Loading embedding model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    dim = model.get_sentence_embedding_dimension()

    # Build FAISS index for cosine similarity (inner product on normalized vectors)
    index = faiss.IndexFlatIP(dim)

    writer = ShardWriter(output_dir, shard_size=shard_size, prefix="final")
    kept = 0
    total = 0

    batch_texts: list[str] = []
    batch_trajs: list[Trajectory] = []

    for traj in read_all_shards(input_dir):
        batch_texts.append(_trajectory_to_text(traj))
        batch_trajs.append(traj)

        if len(batch_texts) >= batch_size:
            kept += _process_batch(batch_texts, batch_trajs, model, index, similarity_threshold, writer)
            total += len(batch_texts)
            batch_texts = []
            batch_trajs = []
            if total % 10_000 == 0:
                logger.info("Processed %d trajectories, kept %d", total, kept)

    # Process remaining
    if batch_texts:
        kept += _process_batch(batch_texts, batch_trajs, model, index, similarity_threshold, writer)
        total += len(batch_texts)

    writer.close()
    logger.info("Deduplication complete: kept %d/%d (removed %d duplicates)", kept, total, total - kept)
    return kept


def _process_batch(
    texts: list[str],
    trajs: list[Trajectory],
    model,
    index,
    threshold: float,
    writer: ShardWriter,
) -> int:
    """Embed a batch, check for duplicates against the index, add unique ones."""
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    embeddings = np.array(embeddings, dtype=np.float32)

    kept = 0
    for i, (emb, traj) in enumerate(zip(embeddings, trajs)):
        emb = emb.reshape(1, -1)

        if index.ntotal > 0:
            scores, _ = index.search(emb, 1)
            if scores[0][0] >= threshold:
                continue  # Duplicate — skip

        index.add(emb)
        writer.write(traj)
        kept += 1

    return kept
