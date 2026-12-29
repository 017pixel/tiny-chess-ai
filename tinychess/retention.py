"""Retention rules for checkpoints and database maintenance.

Training needs recent snapshots for self-play and evaluation, every milestone
and the stable best checkpoint for play/compare. The full periodic history is
kept through lightweight metadata rows (``archived=1``) so learning curves and
evaluation history stay available without keeping every weight file.
"""

from __future__ import annotations

from typing import Iterable

KEEP_KINDS = frozenset({"initial", "milestone", "feedback"})
# Keep every Nth periodic checkpoint as a visible stage of training.
STAGE_ITERS = {"chess": 100, "tiny": 500}
# Keep the latest periodic snapshots for resume/pool rebuilding.
RECENT_PERIODIC = 5


def keep_checkpoint_ids(
    rows: Iterable[dict],
    extra_keep: Iterable[str] = (),
    stage_iters: int = 100,
    recent_periodic: int = RECENT_PERIODIC,
) -> set[str]:
    """Return the ids of checkpoint rows whose weight files must be retained."""
    items = list(rows)
    if not items:
        return set()
    extra = set(extra_keep or ())
    latest_it = max(int(r.get("iteration", 0)) for r in items)
    periodic_its = sorted({int(r.get("iteration", 0)) for r in items if r.get("kind") == "periodic"})
    recent = set(periodic_its[-recent_periodic:]) if recent_periodic > 0 else set()
    keep: set[str] = set()
    for row in items:
        iteration = int(row.get("iteration", 0))
        metrics = row.get("metrics") or {}
        if (
            row.get("is_best")
            or row.get("pinned")
            or row.get("kind") in KEEP_KINDS
            or row.get("id") in extra
            or iteration in (0, 1, latest_it)
            or iteration in recent
            or iteration % stage_iters == 0
            or metrics.get("eval_composite") is not None and iteration % stage_iters == 0
        ):
            keep.add(str(row.get("id")))
    return keep
