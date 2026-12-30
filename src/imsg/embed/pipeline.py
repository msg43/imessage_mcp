"""S6 Postgres embedding pipeline (SPEC §8 S6): finds segments and
attachment chunks lacking embeddings or with a stale `text_sha256`,
embeds them via the configured `TextEmbeddingProvider` in batches, and
writes `segment_embedding` / `attachment_chunk_embedding` rows —
per-batch transactions, so a mid-run failure (model load, OOM) leaves
whatever already committed intact rather than a half-written batch
(SPEC failure mode: "model load failure -> abort run, nothing
partial"). Also embeds images/video-keyframes into
`attachment_mm_embedding` when `embedding.multimodal.enabled` (D3a).

Text fed to the provider is always `imsg.textnorm.normalize_text`-
normalized first (SPEC §9.2: normalization applies "before FTS
insertion and embedding"); `text_sha256`/`media_sha256` are computed
over the *raw* (pre-normalization) content, which is simpler and
sufficient — any raw change that could possibly change the normalized
output also changes the raw hash, so staleness detection never misses
a real change; it can only occasionally re-embed unchanged content
where the raw bytes moved but normalization would have collapsed the
difference (harmless, not a correctness issue).

FTS sidecar sync is a separate concern
(`imsg.embed.fts.sync.sync_fts`) — segment/attachment_chunk content
already carries its own `search_index_event` rows from S4/S5b at the
point it's created or changed; this module only computes vectors.

Stopping between batches (2026-09-24): given a `stop_check`
(`imsg.background_gate`), the run asks it before every text batch and
every image or video, and on a reason stops there — every batch already
embedded is committed, nothing else is started — and raises
`BackgroundWorkDeferred` carrying the partial `EmbedRunReport`. The rows
not reached stay pending for the next run.

Batching (2026-09-15): pending rows are embedded longest-first in
length-sorted, token-budgeted batches (`imsg.embed.batching.
plan_batches` over `imsg.tokens.estimate_tokens` of the normalized
text) rather than in id order in fixed groups of `batch_size`. A
right-padded batch costs `rows x longest row`, so id-order batching
paid for the longest segment in every arbitrary group of 32 — on the
real corpus a 3.9x inflation of the tokens computed, and the model's
padded throughput does not rise with batch size (see
`imsg.embed.batching.DEFAULT_MAX_BATCH_TOKENS`), so that inflation
was a straight 3.9x on wall-clock time. Every result is keyed by its
id and each batch is still its own transaction, so the order of
embedding changes nothing that is observable — only how long it takes.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import structlog

from imsg import constants
from imsg.background_gate import BackgroundWorkDeferred, StopCheck, StopReason
from imsg.embed.batching import DEFAULT_MAX_BATCH_TOKENS, padded_tokens, plan_batches
from imsg.embed.provider import MultimodalEmbeddingProvider, TextEmbeddingProvider
from imsg.embed.vector_codec import vector_literal
from imsg.errors import EmbeddingError, ImageEmbeddingError
from imsg.hashing import sha256_text
from imsg.retrieval.idle_unload import release_freed_memory
from imsg.textnorm import normalize_text
from imsg.tokens import estimate_tokens

if TYPE_CHECKING:
    import psycopg

logger = structlog.get_logger(__name__)

DEFAULT_BATCH_SIZE = 32


@dataclass(frozen=True, slots=True)
class EmbedRunReport:
    segments_embedded: int = 0
    chunks_embedded: int = 0
    attachments_embedded: int = 0
    attachments_skipped_no_frames: int = 0
    """Video attachments whose `frame_ocr` enrichment is done but whose
    persisted keyframe files (`imsg.enrich.pipeline.
    frames_dir_for_attachment`) are missing — e.g. the 30-day artifact
    GC already reclaimed them (SPEC §5.3). Not an error: the caption/
    OCR text already made it into the primary text index; only the
    secondary multimodal vector for that attachment is skipped."""
    attachments_failed: int = 0
    """Image/video attachments the multimodal provider could not embed
    because of the *input* — an unreadable or undecodable file, or a
    keyframe the image tower rejected (`imsg.errors.ImageEmbeddingError`).
    Each is logged with its attachment id and left without an
    `attachment_mm_embedding` row, so the next run tries it again; the
    rest of the run continues. Runtime/model failures are not counted
    here — they still abort the run (SPEC §8 S6)."""
    dry_run: bool = False
    """True when this report came from `run_embed(dry_run=True)` (SPEC
    §8: "takes --dry-run where writes leave the machine") — the
    embedding/multimodal providers were never called (avoiding wasted
    compute) and nothing was written; the counts above are `len(...)`
    of the same read-only pending-lookup helpers the real path uses,
    i.e. "how many would be embedded," not confirmed successes."""


def _pending_segments(conn: psycopg.Connection) -> list[tuple[int, str, str]]:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT s.segment_id, s.rendered_text, se.text_sha256 "
            "FROM segment s LEFT JOIN segment_embedding se ON se.segment_id = s.segment_id "
            "ORDER BY s.segment_id"
        )
        rows = cur.fetchall()
    pending = []
    for segment_id, text, existing_hash in rows:
        h = sha256_text(text)
        if h != existing_hash:
            pending.append((segment_id, text, h))
    return pending


def _pending_chunks(conn: psycopg.Connection) -> list[tuple[int, str, str]]:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT c.chunk_id, c.text, ce.text_sha256 "
            "FROM attachment_chunk c "
            "LEFT JOIN attachment_chunk_embedding ce ON ce.chunk_id = c.chunk_id "
            "ORDER BY c.chunk_id"
        )
        rows = cur.fetchall()
    pending = []
    for chunk_id, text, existing_hash in rows:
        h = sha256_text(text)
        if h != existing_hash:
            pending.append((chunk_id, text, h))
    return pending


PendingRow = tuple[int, str, str]
"""`(id, text, text_sha256)` — what `_pending_segments` / `_pending_chunks`
return: the raw text and the hash the embedding row will record."""

SEGMENT_UPSERT_SQL = """
    INSERT INTO segment_embedding (segment_id, model, dim, text_sha256, vec)
    VALUES (%s, %s, %s, %s, %s::halfvec)
    ON CONFLICT (segment_id) DO UPDATE SET
        model = EXCLUDED.model, dim = EXCLUDED.dim,
        text_sha256 = EXCLUDED.text_sha256, vec = EXCLUDED.vec,
        embedded_at = now()
"""

CHUNK_UPSERT_SQL = """
    INSERT INTO attachment_chunk_embedding (chunk_id, model, dim, text_sha256, vec)
    VALUES (%s, %s, %s, %s, %s::halfvec)
    ON CONFLICT (chunk_id) DO UPDATE SET
        model = EXCLUDED.model, dim = EXCLUDED.dim,
        text_sha256 = EXCLUDED.text_sha256, vec = EXCLUDED.vec,
        embedded_at = now()
"""


def plan_pending_batches(
    pending: list[PendingRow], *, batch_size: int, max_batch_tokens: int
) -> list[list[PendingRow]]:
    """Group pending rows into the batches the provider will see — one
    `embed_documents` call and one transaction each — longest first,
    each bounded by `batch_size` rows and `max_batch_tokens` padded
    tokens (`rows x longest row`, `imsg.embed.batching.plan_batches`).
    The text in every returned row is already `normalize_text`-ed (the
    provider's input); the id and `text_sha256` are the caller's. Row
    lengths are `imsg.tokens.estimate_tokens` of that text — the same
    estimate `segment.token_count` / `attachment_chunk.token_count`
    carry — which is what the budget is denominated in; the provider
    re-packs on its own tokenizer's counts if its budget is tighter.
    A row longer than the budget by itself is embedded alone.
    """
    normalized = [normalize_text(text) for _, text, _ in pending]
    lengths = [max(1, estimate_tokens(text)) for text in normalized]
    groups = plan_batches(lengths, max_batch_size=batch_size, max_batch_tokens=max_batch_tokens)
    return [
        [(pending[i][0], normalized[i], pending[i][2]) for i in group] for group in groups
    ]


class _Stopper:
    """Asks the stop check and remembers the first reason it gave."""

    def __init__(self, check: StopCheck | None) -> None:
        self._check = check
        self.reason: StopReason | None = None

    def should_stop(self) -> bool:
        if self.reason is None and self._check is not None:
            self.reason = self._check()
        return self.reason is not None


def _embed_rows(
    conn: psycopg.Connection,
    provider: TextEmbeddingProvider,
    batches: list[list[PendingRow]],
    *,
    upsert_sql: str,
    kind: str,
    stopper: _Stopper | None = None,
) -> int:
    """Embed and commit `batches` one at a time: a batch's rows land in
    one transaction, and a failure mid-run leaves every earlier batch
    committed and the failing one absent (SPEC §8 S6). A `stopper` that
    says stop ends the loop before the next batch."""
    written = 0
    total_rows = sum(len(batch) for batch in batches)
    total_tokens = sum(estimate_tokens(text) for batch in batches for _, text, _ in batch)
    done_tokens = 0
    for index, batch in enumerate(batches, start=1):
        if stopper is not None and stopper.should_stop():
            logger.info("embed.stopped", kind=kind, batch=index, batches=len(batches))
            break
        started = time.perf_counter()
        vectors = provider.embed_documents([text for _, text, _ in batch])
        if len(vectors) != len(batch):
            raise EmbeddingError(
                f"provider returned {len(vectors)} vectors for a batch of {len(batch)} {kind}s"
            )
        with conn.transaction(), conn.cursor() as cur:
            for (row_id, _, text_hash), vec in zip(batch, vectors, strict=True):
                if len(vec) != provider.dim:
                    raise EmbeddingError(
                        f"provider {provider.model_id!r} returned a {len(vec)}-dim vector "
                        f"for {kind} {row_id}, expected {provider.dim}"
                    )
                cur.execute(
                    upsert_sql,
                    (row_id, provider.model_id, provider.dim, text_hash, vector_literal(vec)),
                )
                written += 1
        lengths = [estimate_tokens(text) for _, text, _ in batch]
        done_tokens += sum(lengths)
        logger.info(
            "embed.batch",
            kind=kind,
            batch=index,
            batches=len(batches),
            rows=len(batch),
            longest_est_tokens=max(lengths),
            padded_est_tokens=padded_tokens(lengths, [list(range(len(batch)))]),
            seconds=round(time.perf_counter() - started, 2),
            rows_done=written,
            rows_total=total_rows,
            est_tokens_done=done_tokens,
            est_tokens_total=total_tokens,
        )
    return written


def _embed_segments(
    conn: psycopg.Connection,
    provider: TextEmbeddingProvider,
    pending: list[PendingRow],
    batch_size: int,
    max_batch_tokens: int = DEFAULT_MAX_BATCH_TOKENS,
    stopper: _Stopper | None = None,
) -> int:
    batches = plan_pending_batches(
        pending, batch_size=batch_size, max_batch_tokens=max_batch_tokens
    )
    return _embed_rows(
        conn, provider, batches, upsert_sql=SEGMENT_UPSERT_SQL, kind="segment", stopper=stopper
    )


def _embed_chunks(
    conn: psycopg.Connection,
    provider: TextEmbeddingProvider,
    pending: list[PendingRow],
    batch_size: int,
    max_batch_tokens: int = DEFAULT_MAX_BATCH_TOKENS,
    stopper: _Stopper | None = None,
) -> int:
    batches = plan_pending_batches(
        pending, batch_size=batch_size, max_batch_tokens=max_batch_tokens
    )
    return _embed_rows(
        conn, provider, batches, upsert_sql=CHUNK_UPSERT_SQL, kind="chunk", stopper=stopper
    )


# --------------------------------------------------------------------------
# secondary multimodal vector (D3a) — images directly, videos via their
# persisted keyframes (imsg.enrich.pipeline.frames_dir_for_attachment)
# --------------------------------------------------------------------------


def _pending_multimodal_images(conn: psycopg.Connection) -> list[tuple[int, str, str]]:
    """(attachment_id, cache_path, media_sha256) — `media_sha256` is
    just the file's own content hash (`attachment.sha256`, from S5a)."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT a.attachment_id, a.cache_path, a.sha256, mm.media_sha256
            FROM attachment a
            LEFT JOIN attachment_mm_embedding mm ON mm.attachment_id = a.attachment_id
            WHERE a.state = 'materialized' AND a.mime_type LIKE 'image/%'
              AND a.cache_path IS NOT NULL AND a.sha256 IS NOT NULL
            """
        )
        rows = cur.fetchall()
    return [
        (attachment_id, cache_path, sha)
        for attachment_id, cache_path, sha, existing in rows
        if sha != existing
    ]


def _frame_paths_from_detail(detail_dict: dict[str, object]) -> list[str]:
    """Extract `frames[*].path` strings from an S5b `frame_ocr`
    enrichment's `detail` jsonb (`imsg.enrich.pipeline._sample_and_run`
    is what writes these), sorted for a stable content-hash input."""
    frames_raw = detail_dict.get("frames")
    if not isinstance(frames_raw, list):
        return []
    paths: list[str] = []
    for frame in frames_raw:
        if isinstance(frame, dict):
            path = frame.get("path")
            if isinstance(path, str) and path:
                paths.append(path)
    return sorted(paths)


def _pending_multimodal_videos(conn: psycopg.Connection) -> list[tuple[int, dict[str, object]]]:
    """(attachment_id, frame_ocr detail jsonb) for videos whose
    `frame_ocr` enrichment is done — the frame paths live in that
    detail (SPEC §7.4: "videos via sampled keyframes ... per-frame
    vectors mean-pooled then re-normalized")."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT a.attachment_id, e.detail, mm.media_sha256
            FROM attachment a
            JOIN enrichment e ON e.attachment_id = a.attachment_id
                AND e.kind = 'frame_ocr' AND e.state = 'done'
            LEFT JOIN attachment_mm_embedding mm ON mm.attachment_id = a.attachment_id
            WHERE a.state = 'materialized' AND a.mime_type LIKE 'video/%'
            """
        )
        rows = cur.fetchall()

    pending: list[tuple[int, dict[str, object]]] = []
    for attachment_id, detail, existing_hash in rows:
        detail_dict: dict[str, object] = json.loads(detail) if isinstance(detail, str) else (detail or {})
        paths = _frame_paths_from_detail(detail_dict)
        if not paths:
            continue
        media_hash = sha256_text("\n".join(paths))
        if media_hash != existing_hash:
            pending.append((attachment_id, detail_dict))
    return pending


def _mean_pool_and_normalize(vectors: list[list[float]]) -> list[float]:
    import math

    dim = len(vectors[0])
    summed = [0.0] * dim
    for vec in vectors:
        for i, v in enumerate(vec):
            summed[i] += v
    mean = [v / len(vectors) for v in summed]
    norm = math.sqrt(sum(v * v for v in mean))
    if norm == 0:
        return mean
    return [v / norm for v in mean]


def _upsert_mm_embedding(
    conn: psycopg.Connection, attachment_id: int, provider: MultimodalEmbeddingProvider, media_sha256: str, vec: list[float]
) -> None:
    if len(vec) != provider.dim:
        raise EmbeddingError(
            f"multimodal provider {provider.model_id!r} returned a {len(vec)}-dim vector "
            f"for attachment {attachment_id}, expected {provider.dim}"
        )
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO attachment_mm_embedding (attachment_id, model, dim, media_sha256, vec)
            VALUES (%s, %s, %s, %s, %s::halfvec)
            ON CONFLICT (attachment_id) DO UPDATE SET
                model = EXCLUDED.model, dim = EXCLUDED.dim,
                media_sha256 = EXCLUDED.media_sha256, vec = EXCLUDED.vec, embedded_at = now()
            """,
            (attachment_id, provider.model_id, provider.dim, media_sha256, vector_literal(vec)),
        )


def _embed_multimodal(
    conn: psycopg.Connection,
    provider: MultimodalEmbeddingProvider,
    stopper: _Stopper | None = None,
) -> tuple[int, int, int]:
    """Returns `(written, skipped_no_frames, failed)`.

    One attachment's bad *input* (`ImageEmbeddingError`: an unreadable
    or undecodable file, a frame the image tower rejects) is logged,
    counted in `failed`, and left without a row — never allowed to abort
    the run, which would leave every attachment after it unembedded
    because of one corrupt photo. Every other `EmbeddingError` is a
    runtime/model problem and still aborts (SPEC §8 S6).
    """
    written = 0
    skipped_no_frames = 0
    failed = 0

    for attachment_id, cache_path, media_sha256 in _pending_multimodal_images(conn):
        if stopper is not None and stopper.should_stop():
            return written, skipped_no_frames, failed
        try:
            vectors = provider.embed_images([Path(cache_path)])
        except ImageEmbeddingError as exc:
            failed += 1
            logger.warning(
                "embed.multimodal_attachment_failed",
                attachment_id=attachment_id,
                kind="image",
                reason=exc.reason,
            )
            continue
        if len(vectors) != 1:
            raise EmbeddingError(
                f"multimodal provider returned {len(vectors)} vectors for 1 image "
                f"(attachment {attachment_id})"
            )
        _upsert_mm_embedding(conn, attachment_id, provider, media_sha256, vectors[0])
        written += 1

    for attachment_id, detail in _pending_multimodal_videos(conn):
        if stopper is not None and stopper.should_stop():
            return written, skipped_no_frames, failed
        frame_paths = [Path(p) for p in _frame_paths_from_detail(detail)]
        existing_paths = [p for p in frame_paths if p.is_file()]
        if not existing_paths:
            skipped_no_frames += 1
            continue
        media_hash = sha256_text("\n".join(str(p) for p in frame_paths))
        try:
            vectors = provider.embed_images(existing_paths)
        except ImageEmbeddingError as exc:
            failed += 1
            logger.warning(
                "embed.multimodal_attachment_failed",
                attachment_id=attachment_id,
                kind="video",
                frame=exc.path.name,
                reason=exc.reason,
            )
            continue
        if len(vectors) != len(existing_paths):
            raise EmbeddingError(
                f"multimodal provider returned {len(vectors)} vectors for "
                f"{len(existing_paths)} frames (attachment {attachment_id})"
            )
        pooled = _mean_pool_and_normalize(vectors)
        _upsert_mm_embedding(conn, attachment_id, provider, media_hash, pooled)
        written += 1

    return written, skipped_no_frames, failed


def _drop_text_model(text_provider: TextEmbeddingProvider) -> None:
    """Free the text embedder before the image tower loads: every text row
    is done by then, and the two resident together took the production
    host to warn memory pressure (2026-12-30: 25 GiB in this process). A
    provider holding no weights has no `unload`; one that has it loads
    again by itself on its next embed."""
    unload = getattr(text_provider, "unload", None)
    if callable(unload):
        unload()
        release_freed_memory()


def run_embed(
    conn: psycopg.Connection,
    text_provider: TextEmbeddingProvider,
    *,
    multimodal_provider: MultimodalEmbeddingProvider | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_batch_tokens: int = DEFAULT_MAX_BATCH_TOKENS,
    dry_run: bool = False,
    stop_check: StopCheck | None = None,
) -> EmbedRunReport:
    """One full embedding pass: every segment/chunk lacking an
    up-to-date embedding, then (if `multimodal_provider` is given)
    every image/video attachment lacking an up-to-date
    `attachment_mm_embedding` (D3a). `batch_size` and
    `max_batch_tokens` bound each text batch — rows and padded tokens
    (`plan_pending_batches`).

    `stop_check` is asked before every batch and every image or video;
    when it gives a reason the run stops there and raises
    `BackgroundWorkDeferred` with the partial report (module docstring).

    `dry_run=True` (SPEC §8: "takes --dry-run where writes leave the
    machine") never calls `text_provider`/`multimodal_provider` at all
    — model calls are real compute worth avoiding on a preview — and
    never calls `_embed_segments`/`_embed_chunks`/`_embed_multimodal`.
    It only calls the existing read-only pending-lookup helpers and
    reports their lengths. The dimension checks below still run first:
    they are plain attribute reads on the provider objects, not model
    calls, so there is no reason to skip that validation even in a
    preview.
    """
    if text_provider.dim != constants.PRIMARY_EMBEDDING_DIM:
        raise EmbeddingError(
            f"text_provider.dim ({text_provider.dim}) does not match the primary "
            f"embedding dimension migration 0001 requires ({constants.PRIMARY_EMBEDDING_DIM}) "
            f"— refusing to embed anything with it"
        )
    if multimodal_provider is not None and multimodal_provider.dim != constants.MULTIMODAL_EMBEDDING_DIM:
        raise EmbeddingError(
            f"multimodal_provider.dim ({multimodal_provider.dim}) does not match the "
            f"multimodal embedding dimension migration 0002 requires "
            f"({constants.MULTIMODAL_EMBEDDING_DIM}) — refusing to embed anything with it"
        )

    if dry_run:
        pending_images = _pending_multimodal_images(conn) if multimodal_provider is not None else []
        pending_videos = _pending_multimodal_videos(conn) if multimodal_provider is not None else []
        return EmbedRunReport(
            segments_embedded=len(_pending_segments(conn)),
            chunks_embedded=len(_pending_chunks(conn)),
            attachments_embedded=len(pending_images) + len(pending_videos),
            attachments_skipped_no_frames=0,
            dry_run=True,
        )

    stopper = _Stopper(stop_check)
    segments_written = _embed_segments(
        conn, text_provider, _pending_segments(conn), batch_size, max_batch_tokens, stopper
    )
    chunks_written = 0
    if stopper.reason is None:
        chunks_written = _embed_chunks(
            conn, text_provider, _pending_chunks(conn), batch_size, max_batch_tokens, stopper
        )

    attachments_written = 0
    skipped_no_frames = 0
    attachments_failed = 0
    if multimodal_provider is not None and stopper.reason is None:
        _drop_text_model(text_provider)
        attachments_written, skipped_no_frames, attachments_failed = _embed_multimodal(
            conn, multimodal_provider, stopper
        )

    report = EmbedRunReport(
        segments_embedded=segments_written,
        chunks_embedded=chunks_written,
        attachments_embedded=attachments_written,
        attachments_skipped_no_frames=skipped_no_frames,
        attachments_failed=attachments_failed,
    )
    if stopper.reason is not None:
        raise BackgroundWorkDeferred(stopper.reason, partial=report)
    return report


__all__ = [
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_MAX_BATCH_TOKENS",
    "EmbedRunReport",
    "PendingRow",
    "plan_pending_batches",
    "run_embed",
]
