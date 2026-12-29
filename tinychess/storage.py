"""SQLite persistence for runs, checkpoints, metrics, games, evals and live state."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Iterable, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    created_at REAL NOT NULL,
    config_json TEXT NOT NULL,
    reward_profile TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'created',
    notes TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS checkpoints (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    iteration INTEGER NOT NULL,
    games_played INTEGER NOT NULL,
    kind TEXT NOT NULL,
    path TEXT NOT NULL,
    created_at REAL NOT NULL,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    is_best INTEGER NOT NULL DEFAULT 0,
    archived INTEGER NOT NULL DEFAULT 0,
    pinned INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_checkpoints_run ON checkpoints(run_id, games_played);
CREATE TABLE IF NOT EXISTS metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    iteration INTEGER NOT NULL,
    ts REAL NOT NULL,
    games_total INTEGER NOT NULL DEFAULT 0,
    games_in_iter INTEGER NOT NULL DEFAULT 0,
    games_per_sec REAL,
    duration_s REAL,
    learning_rate REAL,
    policy_loss REAL,
    value_loss REAL,
    entropy REAL,
    approx_kl REAL,
    clip_frac REAL,
    shaping_alpha REAL,
    reward_mean REAL,
    reward_outcome REAL,
    reward_capture REAL,
    reward_promotion REAL,
    reward_check REAL,
    reward_center REAL,
    reward_advance REAL,
    reward_repeat REAL,
    white_win_rate REAL,
    draw_rate REAL,
    black_win_rate REAL,
    avg_plies REAL,
    extra_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_metrics_run ON metrics(run_id, iteration);
CREATE TABLE IF NOT EXISTS eval_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    checkpoint_id TEXT,
    iteration INTEGER NOT NULL,
    opponent TEXT NOT NULL,
    games INTEGER NOT NULL,
    wins INTEGER NOT NULL,
    draws INTEGER NOT NULL,
    losses INTEGER NOT NULL,
    score REAL NOT NULL,
    elo REAL NOT NULL,
    ci_low REAL,
    ci_high REAL,
    avg_plies REAL,
    detail_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_eval_run ON eval_results(run_id, iteration);
CREATE INDEX IF NOT EXISTS idx_eval_cp ON eval_results(checkpoint_id);
CREATE TABLE IF NOT EXISTS games (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    iteration INTEGER NOT NULL,
    checkpoint_id TEXT,
    white_agent TEXT NOT NULL,
    black_agent TEXT NOT NULL,
    white_kind TEXT NOT NULL,
    black_kind TEXT NOT NULL,
    result TEXT NOT NULL,
    termination TEXT NOT NULL,
    plies INTEGER NOT NULL,
    moves TEXT NOT NULL,
    reward_white REAL NOT NULL DEFAULT 0,
    reward_black REAL NOT NULL DEFAULT 0,
    reward_breakdown_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_games_run_iter ON games(run_id, iteration);
CREATE INDEX IF NOT EXISTS idx_games_run_cp ON games(run_id, checkpoint_id);
CREATE INDEX IF NOT EXISTS idx_games_result ON games(run_id, result);
CREATE TABLE IF NOT EXISTS live_status (
    run_id TEXT PRIMARY KEY,
    heartbeat REAL NOT NULL,
    status TEXT NOT NULL,
    iteration INTEGER,
    payload_json TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS control (
    run_id TEXT PRIMARY KEY,
    paused INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS duel_requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    checkpoint_a TEXT NOT NULL,
    checkpoint_b TEXT NOT NULL,
    games INTEGER NOT NULL DEFAULT 100,
    status TEXT NOT NULL DEFAULT 'pending',
    result_json TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS solver_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT,
    created_at REAL NOT NULL,
    result_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS play_sessions (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    checkpoint_id TEXT NOT NULL,
    human_color INTEGER NOT NULL DEFAULT 0,
    style TEXT NOT NULL DEFAULT 'best',
    moves TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_play_sessions_run ON play_sessions(run_id, updated_at);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS human_games (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT UNIQUE,
    run_id TEXT NOT NULL,
    game_type TEXT NOT NULL DEFAULT 'chess',
    checkpoint_id TEXT,
    human_color INTEGER NOT NULL DEFAULT 0,
    style TEXT NOT NULL DEFAULT 'best',
    moves TEXT NOT NULL DEFAULT '',
    fens_json TEXT NOT NULL DEFAULT '[]',
    result TEXT NOT NULL,
    termination TEXT NOT NULL,
    plies INTEGER NOT NULL DEFAULT 0,
    human_won INTEGER,
    status TEXT NOT NULL DEFAULT 'pending',
    analysis_json TEXT NOT NULL DEFAULT '{}',
    training_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_human_games_run ON human_games(run_id, created_at);
CREATE TABLE IF NOT EXISTS human_feedback_positions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id INTEGER NOT NULL,
    run_id TEXT NOT NULL,
    ply INTEGER NOT NULL,
    fen TEXT NOT NULL,
    side_to_move INTEGER NOT NULL DEFAULT 0,
    human_move TEXT NOT NULL,
    human_san TEXT NOT NULL DEFAULT '',
    best_move TEXT,
    best_san TEXT NOT NULL DEFAULT '',
    score_before REAL,
    score_after REAL,
    cp_loss REAL,
    quality TEXT NOT NULL DEFAULT 'good',
    tags_json TEXT NOT NULL DEFAULT '[]',
    phase TEXT NOT NULL DEFAULT 'middlegame',
    is_holdout INTEGER NOT NULL DEFAULT 0,
    trained_count INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_hfp_run ON human_feedback_positions(run_id, is_holdout);
CREATE INDEX IF NOT EXISTS idx_hfp_game ON human_feedback_positions(game_id);
CREATE TABLE IF NOT EXISTS human_feedback_updates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    game_id INTEGER,
    checkpoint_id TEXT,
    iteration INTEGER NOT NULL DEFAULT 0,
    positions INTEGER NOT NULL DEFAULT 0,
    train_positions INTEGER NOT NULL DEFAULT 0,
    holdout_positions INTEGER NOT NULL DEFAULT 0,
    steps INTEGER NOT NULL DEFAULT 0,
    loss_before REAL,
    loss_after REAL,
    holdout_loss_before REAL,
    holdout_loss_after REAL,
    holdout_top1_before REAL,
    holdout_top1_after REAL,
    train_top1_before REAL,
    train_top1_after REAL,
    weight_sum REAL,
    detail_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_hfu_run ON human_feedback_updates(run_id, created_at);
"""


def _row(row: sqlite3.Row | None) -> Optional[dict]:
    return dict(row) if row is not None else None


def _loads(value: Optional[str], default: Any = None) -> Any:
    if value is None or value == "":
        return default
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


class Database:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=8000")
        return conn

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA)
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(checkpoints)")}
            if "archived" not in cols:
                conn.execute("ALTER TABLE checkpoints ADD COLUMN archived INTEGER NOT NULL DEFAULT 0")
            if "pinned" not in cols:
                conn.execute("ALTER TABLE checkpoints ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0")

    # ---------------- runs ----------------
    def create_run(self, run_id: str, name: str, config: dict, reward_profile: str, notes: str = "") -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO runs(id, name, created_at, config_json, reward_profile, status, notes) VALUES (?,?,?,?,?,?,?)",
                (run_id, name, time.time(), json.dumps(config), reward_profile, "created", notes),
            )
            conn.execute("INSERT OR IGNORE INTO control(run_id, paused, updated_at) VALUES (?,?,?)", (run_id, 0, time.time()))

    def update_run(self, run_id: str, status: Optional[str] = None, notes: Optional[str] = None) -> None:
        with self.connect() as conn:
            if status is not None:
                conn.execute("UPDATE runs SET status=? WHERE id=?", (status, run_id))
            if notes is not None:
                conn.execute("UPDATE runs SET notes=? WHERE id=?", (notes, run_id))

    def get_run(self, run_id: str) -> Optional[dict]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        d = _row(row)
        if d:
            d["config"] = _loads(d.pop("config_json"), {})
        return d

    def list_runs(self) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM runs ORDER BY created_at DESC").fetchall()
        out = []
        for row in rows:
            d = dict(row)
            d["config"] = _loads(d.pop("config_json"), {})
            out.append(d)
        return out

    def get_active_run(self) -> Optional[str]:
        """Primary run: earliest-created run that is still active, else most recent heartbeat."""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT r.id, r.created_at, r.status, l.heartbeat, l.status AS live_status "
                "FROM runs r LEFT JOIN live_status l ON l.run_id = r.id ORDER BY r.created_at ASC"
            ).fetchall()
        if not rows:
            return None
        now = time.time()
        for r in rows:
            if (r["heartbeat"] is not None and now - r["heartbeat"] <= 30
                    and r["live_status"] in ("running", "eval", "duel", "paused")):
                return r["id"]
        for r in rows:
            if r["status"] == "running":
                return r["id"]
        live = [r for r in rows if r["heartbeat"] is not None]
        if live:
            live.sort(key=lambda r: r["heartbeat"], reverse=True)
            return live[0]["id"]
        return rows[-1]["id"]

    # ---------------- checkpoints ----------------
    def insert_checkpoint(
        self, cp_id: str, run_id: str, iteration: int, games_played: int,
        kind: str, path: str, metrics: dict, is_best: bool = False,
    ) -> None:
        with self.connect() as conn:
            if is_best:
                conn.execute("UPDATE checkpoints SET is_best=0 WHERE run_id=?", (run_id,))
            conn.execute(
                "INSERT OR REPLACE INTO checkpoints(id, run_id, iteration, games_played, kind, path, created_at, metrics_json, is_best, archived, pinned) "
                "VALUES (?,?,?,?,?,?,?,?,?,0,0)",
                (cp_id, run_id, iteration, games_played, kind, path, time.time(), json.dumps(metrics), 1 if is_best else 0),
            )

    def mark_best(self, cp_id: str, run_id: str) -> None:
        with self.connect() as conn:
            conn.execute("UPDATE checkpoints SET is_best=0 WHERE run_id=?", (run_id,))
            conn.execute("UPDATE checkpoints SET is_best=1 WHERE id=?", (cp_id,))

    def update_checkpoint_metrics(self, cp_id: str, updates: dict) -> None:
        with self.connect() as conn:
            row = conn.execute("SELECT metrics_json FROM checkpoints WHERE id=?", (cp_id,)).fetchone()
            if not row:
                return
            metrics = _loads(row["metrics_json"], {})
            metrics.update(updates)
            conn.execute("UPDATE checkpoints SET metrics_json=? WHERE id=?", (json.dumps(metrics), cp_id))

    def _cp_row(self, row: sqlite3.Row) -> dict:
        d = dict(row)
        d["metrics"] = _loads(d.pop("metrics_json"), {})
        d["archived"] = bool(d.get("archived"))
        d["pinned"] = bool(d.get("pinned"))
        return d

    def get_checkpoints(self, run_id: str) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM checkpoints WHERE run_id=? AND archived=0 ORDER BY games_played ASC, iteration ASC",
                (run_id,),
            ).fetchall()
        return [self._cp_row(r) for r in rows]

    def get_checkpoint(self, cp_id: str) -> Optional[dict]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM checkpoints WHERE id=? AND archived=0", (cp_id,)).fetchone()
        return self._cp_row(row) if row else None

    def get_checkpoint_pins(self, run_id: str) -> set[str]:
        """Checkpoint ids still referenced by playable sessions, duels or feedback."""
        queries = (
            "SELECT checkpoint_id FROM human_games WHERE run_id=? AND checkpoint_id IS NOT NULL",
            "SELECT checkpoint_id FROM play_sessions WHERE run_id=? AND checkpoint_id IS NOT NULL",
            "SELECT checkpoint_a FROM duel_requests WHERE run_id=? AND checkpoint_a IS NOT NULL",
            "SELECT checkpoint_b FROM duel_requests WHERE run_id=? AND checkpoint_b IS NOT NULL",
            "SELECT checkpoint_id FROM human_feedback_updates WHERE run_id=? AND checkpoint_id IS NOT NULL",
        )
        out: set[str] = set()
        with self.connect() as conn:
            for sql in queries:
                out.update(str(r[0]) for r in conn.execute(sql, (run_id,)).fetchall() if r[0])
        return out

    def archive_checkpoints(self, cp_ids: Iterable[str]) -> int:
        ids = [str(i) for i in cp_ids]
        if not ids:
            return 0
        changed = 0
        with self.connect() as conn:
            for start in range(0, len(ids), 500):
                chunk = ids[start:start + 500]
                marks = ",".join("?" * len(chunk))
                cur = conn.execute(f"UPDATE checkpoints SET archived=1 WHERE id IN ({marks}) AND archived=0", chunk)
                changed += int(cur.rowcount or 0)
        return changed

    def pin_checkpoints(self, cp_ids: Iterable[str]) -> int:
        ids = [str(i) for i in cp_ids]
        if not ids:
            return 0
        changed = 0
        with self.connect() as conn:
            for start in range(0, len(ids), 500):
                chunk = ids[start:start + 500]
                marks = ",".join("?" * len(chunk))
                cur = conn.execute(f"UPDATE checkpoints SET pinned=1 WHERE id IN ({marks})", chunk)
                changed += int(cur.rowcount or 0)
        return changed

    def prune_checkpoints(self, run_id: str, stage_iters: int = 100, extra_keep: Iterable[str] = ()) -> int:
        """Archive old periodic weight files while keeping stages, best and pins.

        Metadata rows stay for progress/eval history; ``archived=1`` hides them
        from pickers and pool reconstruction. Only archived weight files are
        deleted, never a best/milestone/pinned checkpoint.
        """
        from .retention import keep_checkpoint_ids

        rows = self.get_checkpoints(run_id)
        if not rows:
            return 0
        keep = keep_checkpoint_ids(rows, self.get_checkpoint_pins(run_id) | set(extra_keep), stage_iters)
        drop = [r for r in rows if r["id"] not in keep]
        if not drop:
            return 0
        with self.connect() as conn:
            conn.executemany("UPDATE checkpoints SET archived=1 WHERE id=?", [(r["id"],) for r in drop])
        data_root = self.path.parent.resolve()
        for r in drop:
            path = Path(str(r["path"]))
            if not path.is_absolute():
                candidate = data_root / path
                if not candidate.exists():
                    candidate = data_root.parent / path
                path = candidate
            try:
                resolved = path.resolve()
            except OSError:
                continue
            if resolved.suffix != ".pt" or data_root not in resolved.parents:
                continue
            try:
                resolved.unlink(missing_ok=True)
            except OSError as exc:  # pragma: no cover - permission/IO warning
                import logging
                logging.getLogger("tinychess.storage").warning("could not delete %s: %s", resolved, exc)
        return len(drop)

    def delete_games_before_keep_last(self, run_id: str, keep_last: int = 200) -> int:
        """Delete old self-play rows for an archived run, keeping recent ones playable."""
        keep = max(0, int(keep_last))
        with self.connect() as conn:
            if keep:
                cutoff = conn.execute(
                    "SELECT id FROM games WHERE run_id=? ORDER BY id DESC LIMIT 1 OFFSET ?",
                    (run_id, keep - 1),
                ).fetchone()
                if cutoff is None:
                    return 0
                cur = conn.execute("DELETE FROM games WHERE run_id=? AND id < ?", (run_id, int(cutoff[0])))
            else:
                cur = conn.execute("DELETE FROM games WHERE run_id=?", (run_id,))
            return int(cur.rowcount or 0)

    def vacuum(self) -> None:
        conn = sqlite3.connect(str(self.path), timeout=60.0)
        try:
            conn.execute("PRAGMA busy_timeout=30000")
            conn.execute("VACUUM")
        finally:
            conn.close()

    def truncate_after(self, run_id: str, iteration: int) -> None:
        """Drop uncheckpointed iterations after a crash so resume stays consistent."""
        with self.connect() as conn:
            conn.execute("DELETE FROM metrics WHERE run_id=? AND iteration>?", (run_id, iteration))
            conn.execute("DELETE FROM games WHERE run_id=? AND iteration>?", (run_id, iteration))
            conn.execute("DELETE FROM eval_results WHERE run_id=? AND iteration>?", (run_id, iteration))
            conn.execute("DELETE FROM checkpoints WHERE run_id=? AND iteration>?", (run_id, iteration))

    def best_checkpoint(self, run_id: str) -> Optional[dict]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM checkpoints WHERE run_id=? AND is_best=1 AND archived=0 ORDER BY id DESC LIMIT 1", (run_id,)
            ).fetchone()
        return self._cp_row(row) if row else None

    def count_checkpoints(self, run_id: str) -> int:
        with self.connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM checkpoints WHERE run_id=? AND archived=0", (run_id,)).fetchone()[0])

    def first_evaluated_checkpoint(self, run_id: str) -> Optional[dict]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM checkpoints WHERE run_id=? AND archived=0 AND metrics_json LIKE '%\"eval_summary\": [{%' "
                "ORDER BY games_played ASC, iteration ASC LIMIT 1", (run_id,)
            ).fetchone()
        return self._cp_row(row) if row else None

    def latest_full_eval_checkpoint(self, run_id: str) -> Optional[dict]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM checkpoints WHERE run_id=? AND archived=0 AND metrics_json LIKE '%\"eval_composite\":%' "
                "ORDER BY games_played DESC, iteration DESC, id DESC LIMIT 1", (run_id,)
            ).fetchone()
        return self._cp_row(row) if row else None

    def progress_points(self, run_id: str) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT iteration, games_played, metrics_json FROM checkpoints WHERE run_id=? "
                "AND metrics_json LIKE '%\"eval_composite\":%' ORDER BY games_played ASC, iteration ASC", (run_id,)
            ).fetchall()
        out = []
        for r in rows:
            m = _loads(r["metrics_json"], {})
            comp = m.get("eval_composite")
            if comp is not None:
                out.append({"games_played": r["games_played"], "iteration": r["iteration"], "composite": comp})
        return out

    def latest_checkpoint(self, run_id: str, kind: Optional[str] = None) -> Optional[dict]:
        with self.connect() as conn:
            if kind:
                row = conn.execute(
                    "SELECT * FROM checkpoints WHERE run_id=? AND archived=0 AND kind=? ORDER BY games_played DESC, iteration DESC LIMIT 1",
                    (run_id, kind),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM checkpoints WHERE run_id=? AND archived=0 ORDER BY games_played DESC, iteration DESC, id DESC LIMIT 1",
                    (run_id,),
                ).fetchone()
        return self._cp_row(row) if row else None

    _HAS_EVAL_SQL = "metrics_json LIKE '%\"eval_summary\": [{%'"

    def checkpoints_page(
        self, run_id: str, scope: str = "important", query: str = "",
        offset: int = 0, limit: int = 20,
    ) -> tuple[list[dict], int, dict[str, int]]:
        """Paged / searchable checkpoints for lazy loading and the version picker."""
        offset = max(0, int(offset))
        limit = max(1, min(int(limit), 200))
        has_eval = self._HAS_EVAL_SQL
        scopes = {
            "all": ("1=1", "games_played DESC, iteration DESC"),
            "important": (
                f"(kind IN ('milestone','initial') OR is_best=1 OR {has_eval})",
                "is_best DESC, games_played DESC, iteration DESC",
            ),
            "evaluated": (has_eval, "games_played DESC, iteration DESC"),
            "picker": (
                "1=1",
                f"is_best DESC, ({has_eval}) DESC, CASE kind WHEN 'milestone' THEN 0 ELSE 1 END, "
                "games_played DESC, iteration DESC",
            ),
            "latest": ("1=1", "games_played DESC, iteration DESC"),
        }
        base, order = scopes.get(scope, scopes["important"])
        params: list = [run_id]
        where = f"run_id=? AND archived=0 AND ({base})"
        q = (query or "").strip()
        if q:
            ql = q.lower()
            parts: list[str] = []
            qparams: list = []
            if "bester" in ql or ql in ("best", "beste"):
                parts.append("is_best=1")
            if "meilenstein" in ql:
                parts.append("kind='milestone'")
            if "start" in ql:
                parts.append("kind='initial'")
            digits = re.sub(r"\D", "", q)
            if digits:
                parts.append(
                    "(CAST(games_played AS TEXT) LIKE ? OR CAST(iteration AS TEXT) LIKE ? "
                    "OR (kind='milestone' AND metrics_json LIKE ?))"
                )
                qparams.extend([digits + "%", digits + "%", '%\"milestones\": [' + digits + "%"])
            parts.append("id LIKE ?")
            qparams.append("%" + q + "%")
            where += " AND (" + " OR ".join(parts) + ")"
            params.extend(qparams)
        with self.connect() as conn:
            total = int(conn.execute(f"SELECT COUNT(*) FROM checkpoints WHERE {where}", params).fetchone()[0])
            rows = conn.execute(
                f"SELECT * FROM checkpoints WHERE {where} ORDER BY {order} LIMIT ? OFFSET ?",
                params + [limit, offset],
            ).fetchall()
            all_total = int(conn.execute("SELECT COUNT(*) FROM checkpoints WHERE run_id=? AND archived=0", (run_id,)).fetchone()[0])
            important_total = int(conn.execute(
                f"SELECT COUNT(*) FROM checkpoints WHERE run_id=? AND archived=0 AND {scopes['important'][0]}", (run_id,)
            ).fetchone()[0])
        return [self._cp_row(r) for r in rows], total, {"all": all_total, "important": important_total}

    # ---------------- metrics ----------------
    METRIC_COLUMNS = (
        "iteration", "ts", "games_total", "games_in_iter", "games_per_sec", "duration_s",
        "learning_rate", "policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac",
        "shaping_alpha", "reward_mean", "reward_outcome", "reward_capture", "reward_promotion",
        "reward_check", "reward_center", "reward_advance", "reward_repeat", "white_win_rate",
        "draw_rate", "black_win_rate", "avg_plies",
    )

    def insert_metric(self, run_id: str, data: dict) -> None:
        cols = ["run_id"] + list(self.METRIC_COLUMNS) + ["extra_json"]
        defaults = {"iteration": 0, "ts": time.time(), "games_total": 0, "games_in_iter": 0}
        vals = [run_id] + [
            data.get(c) if data.get(c) is not None else defaults.get(c) for c in self.METRIC_COLUMNS
        ] + [json.dumps(data.get("extra", {}))]
        placeholders = ",".join("?" * len(cols))
        with self.connect() as conn:
            conn.execute(f"INSERT INTO metrics({','.join(cols)}) VALUES ({placeholders})", vals)

    def get_metrics(self, run_id: str, limit: Optional[int] = None) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM metrics WHERE run_id=? ORDER BY iteration ASC, id ASC", (run_id,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["extra"] = _loads(d.pop("extra_json"), {})
            out.append(d)
        if limit and len(out) > limit:
            # even downsampling, always keep first and last
            n = limit
            idxs = [round(i * (len(out) - 1) / (n - 1)) for i in range(n)]
            out = [out[i] for i in idxs]
        return out

    def get_metric_series(self, run_id: str) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT iteration, ts, games_total, reward_mean, policy_loss, value_loss FROM metrics "
                "WHERE run_id=? ORDER BY iteration ASC, id ASC", (run_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def latest_metric(self, run_id: str) -> Optional[dict]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM metrics WHERE run_id=? ORDER BY iteration DESC, id DESC LIMIT 1", (run_id,)
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["extra"] = _loads(d.pop("extra_json"), {})
        return d

    # ---------------- eval ----------------
    def insert_eval_result(self, data: dict) -> int:
        cols = (
            "run_id", "checkpoint_id", "iteration", "opponent", "games", "wins", "draws",
            "losses", "score", "elo", "ci_low", "ci_high", "avg_plies", "detail_json", "created_at",
        )
        vals = (
            data.get("run_id"), data.get("checkpoint_id"), data.get("iteration"), data.get("opponent"),
            data.get("games"), data.get("wins"), data.get("draws"), data.get("losses"),
            data.get("score"), data.get("elo"), data.get("ci_low"), data.get("ci_high"),
            data.get("avg_plies"), json.dumps(data.get("detail", {})), data.get("created_at", time.time()),
        )
        with self.connect() as conn:
            cur = conn.execute(f"INSERT INTO eval_results({','.join(cols)}) VALUES ({','.join('?'*len(cols))})", vals)
            return int(cur.lastrowid)

    def _eval_row(self, row: sqlite3.Row) -> dict:
        d = dict(row)
        d["detail"] = _loads(d.pop("detail_json"), {})
        return d

    def get_evals_for_checkpoint(self, checkpoint_id: str) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM eval_results WHERE checkpoint_id=? ORDER BY id ASC", (checkpoint_id,)
            ).fetchall()
        out = []
        seen = {}
        for r in rows:
            d = self._eval_row(r)
            seen[d["opponent"]] = d
        out.extend(seen.values())
        order = {"random": 0, "greedy": 1, "minimax_d2": 2, "minimax_d3": 3, "minimax_d4": 3}
        out.sort(key=lambda x: order.get(x["opponent"], 9))
        return out

    def get_latest_evals(self, run_id: str) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM eval_results WHERE id IN ("
                "SELECT MAX(id) FROM eval_results WHERE run_id=? GROUP BY opponent)"
                " ORDER BY id DESC", (run_id,)
            ).fetchall()
        latest = [self._eval_row(r) for r in rows]
        order = {"random": 0, "greedy": 1, "minimax_d2": 2, "minimax_d3": 3, "minimax_d4": 3}
        return sorted(latest, key=lambda x: order.get(x["opponent"], 9))

    def get_eval_history_slim(self, run_id: str) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT iteration, opponent, score, elo FROM eval_results WHERE run_id=? ORDER BY id ASC", (run_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def get_eval_history(self, run_id: str) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM eval_results WHERE run_id=? ORDER BY iteration ASC, id ASC", (run_id,)
            ).fetchall()
        return [self._eval_row(r) for r in rows]

    # ---------------- games ----------------
    GAME_COLS = (
        "run_id", "iteration", "checkpoint_id", "white_agent", "black_agent", "white_kind",
        "black_kind", "result", "termination", "plies", "moves", "reward_white", "reward_black",
        "reward_breakdown_json", "created_at",
    )

    def insert_games(self, games: Iterable[dict]) -> None:
        rows = []
        for g in games:
            rows.append((
                g["run_id"], g["iteration"], g.get("checkpoint_id"), g["white_agent"], g["black_agent"],
                g["white_kind"], g["black_kind"], g["result"], g["termination"], g["plies"],
                g["moves"] if isinstance(g["moves"], str) else " ".join(g["moves"]),
                g.get("reward_white", 0.0), g.get("reward_black", 0.0),
                json.dumps(g.get("reward_breakdown", {})), g.get("created_at", time.time()),
            ))
        if not rows:
            return
        with self.connect() as conn:
            conn.executemany(
                f"INSERT INTO games({','.join(self.GAME_COLS)}) VALUES ({','.join('?'*len(self.GAME_COLS))})",
                rows,
            )

    def _game_row(self, row: sqlite3.Row, include_moves: bool = True) -> dict:
        d = dict(row)
        if not include_moves:
            d.pop("moves", None)
        d["reward_breakdown"] = _loads(d.pop("reward_breakdown_json", None), {})
        return d

    def get_games(
        self, run_id: str, checkpoint_id: Optional[str] = None, result: Optional[str] = None,
        color: Optional[str] = None, opponent_kind: Optional[str] = None, kind: Optional[str] = None,
        limit: int = 50, offset: int = 0,
    ) -> tuple[list[dict], int]:
        where = ["run_id=?"]
        params: list[Any] = [run_id]
        if checkpoint_id:
            where.append("checkpoint_id=?")
            params.append(checkpoint_id)
        if result:
            where.append("result=?")
            params.append(result)
        if color == "white":
            where.append("(" + " OR ".join(f"{k}='learner'" for k in ("white_kind",)) + ")")
        elif color == "black":
            where.append("black_kind='learner'")
        if kind:
            where.append("(white_kind=? OR black_kind=?)")
            params.extend([kind, kind])
        w = " AND ".join(where)
        with self.connect() as conn:
            total = conn.execute(f"SELECT COUNT(*) FROM games WHERE {w}", params).fetchone()[0]
            rows = conn.execute(
                f"SELECT * FROM games WHERE {w} ORDER BY id DESC LIMIT ? OFFSET ?",
                params + [limit, offset],
            ).fetchall()
        return [self._game_row(r, include_moves=False) for r in rows], int(total)

    def get_game(self, game_id: int) -> Optional[dict]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM games WHERE id=?", (game_id,)).fetchone()
        return self._game_row(row) if row else None

    def get_showcase_games(self, run_id: str, limit: int = 8) -> list[dict]:
        """Watchable games from the most recent iteration: decisive and short first."""
        with self.connect() as conn:
            row = conn.execute(
                "SELECT MAX(iteration) AS it FROM games WHERE run_id=?", (run_id,)
            ).fetchone()
            it = row["it"] if row else None
            if it is None:
                return []
            rows = conn.execute(
                "SELECT * FROM games WHERE run_id=? AND iteration=? ORDER BY id DESC LIMIT 160",
                (run_id, it),
            ).fetchall()
        games = [self._game_row(r, include_moves=True) for r in rows]
        for g in games:
            g["moves"] = g["moves"].split() if g["moves"] else []
        decisive = [g for g in games if g["result"] != "1/2-1/2"]
        draws = [g for g in games if g["result"] == "1/2-1/2"]
        decisive.sort(key=lambda g: g["plies"])
        draws.sort(key=lambda g: g["plies"])
        # Mix: mostly short decisive games, plus the shortest draws as contrast.
        picked = decisive[: max(1, limit - 2)] + draws[: max(0, limit - len(decisive[: max(1, limit - 2)]))]
        if len(picked) < limit:
            rest = [g for g in games if g not in picked]
            rest.sort(key=lambda g: g["plies"])
            picked.extend(rest[: limit - len(picked)])
        return picked[:limit]

    # ---------------- live / control ----------------
    def upsert_live(self, run_id: str, status: str, iteration: int, payload: dict, heartbeat: Optional[float] = None) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO live_status(run_id, heartbeat, status, iteration, payload_json) VALUES (?,?,?,?,?) "
                "ON CONFLICT(run_id) DO UPDATE SET heartbeat=excluded.heartbeat, status=excluded.status, "
                "iteration=excluded.iteration, payload_json=excluded.payload_json",
                (run_id, heartbeat if heartbeat is not None else time.time(), status, iteration, json.dumps(payload)),
            )

    def heartbeat(self, run_id: str, status: str, iteration: int, payload: Optional[dict] = None) -> None:
        with self.connect() as conn:
            if payload is None:
                row = conn.execute("SELECT payload_json FROM live_status WHERE run_id=?", (run_id,)).fetchone()
                payload = _loads(row["payload_json"], {}) if row else {}
            conn.execute(
                "INSERT INTO live_status(run_id, heartbeat, status, iteration, payload_json) VALUES (?,?,?,?,?) "
                "ON CONFLICT(run_id) DO UPDATE SET heartbeat=excluded.heartbeat, status=excluded.status, "
                "iteration=excluded.iteration, payload_json=excluded.payload_json",
                (run_id, time.time(), status, iteration, json.dumps(payload)),
            )

    def get_live(self, run_id: Optional[str] = None) -> Optional[dict]:
        with self.connect() as conn:
            if run_id is None:
                row = conn.execute("SELECT * FROM live_status ORDER BY heartbeat DESC LIMIT 1").fetchone()
            else:
                row = conn.execute("SELECT * FROM live_status WHERE run_id=?", (run_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["payload"] = _loads(d.pop("payload_json"), {})
        return d

    def set_paused(self, run_id: str, paused: bool) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO control(run_id, paused, updated_at) VALUES (?,?,?) "
                "ON CONFLICT(run_id) DO UPDATE SET paused=excluded.paused, updated_at=excluded.updated_at",
                (run_id, 1 if paused else 0, time.time()),
            )

    def is_paused(self, run_id: str) -> bool:
        with self.connect() as conn:
            row = conn.execute("SELECT paused FROM control WHERE run_id=?", (run_id,)).fetchone()
        return bool(row["paused"]) if row else False

    # ---------------- duels ----------------
    def create_duel(self, run_id: str, checkpoint_a: str, checkpoint_b: str, games: int = 100) -> int:
        now = time.time()
        with self.connect() as conn:
            cur = conn.execute(
                "INSERT INTO duel_requests(run_id, checkpoint_a, checkpoint_b, games, status, created_at, updated_at) "
                "VALUES (?,?,?,?,?,?,?)",
                (run_id, checkpoint_a, checkpoint_b, games, "pending", now, now),
            )
            return int(cur.lastrowid)

    def get_duel(self, duel_id: int) -> Optional[dict]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM duel_requests WHERE id=?", (duel_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["result"] = _loads(d.pop("result_json"), None)
        return d

    def get_pending_duels(self, run_id: Optional[str] = None) -> list[dict]:
        with self.connect() as conn:
            if run_id:
                rows = conn.execute("SELECT * FROM duel_requests WHERE status='pending' AND run_id=? ORDER BY id ASC", (run_id,)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM duel_requests WHERE status='pending' ORDER BY id ASC").fetchall()
        return [dict(r) for r in rows]

    def claim_duel(self, duel_id: int) -> bool:
        with self.connect() as conn:
            cur = conn.execute(
                "UPDATE duel_requests SET status='running', updated_at=? WHERE id=? AND status='pending'",
                (time.time(), duel_id),
            )
            return cur.rowcount > 0

    def complete_duel(self, duel_id: int, result: dict, status: str = "done") -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE duel_requests SET status=?, result_json=?, updated_at=? WHERE id=?",
                (status, json.dumps(result), time.time(), duel_id),
            )

    # ---------------- human vs checkpoint sessions ----------------
    def create_play_session(self, session_id: str, run_id: str, checkpoint_id: str,
                            human_color: int, style: str, moves: list[str]) -> None:
        now = time.time()
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO play_sessions(id, run_id, checkpoint_id, human_color, style, moves, created_at, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (session_id, run_id, checkpoint_id, human_color, style, " ".join(moves), now, now),
            )

    def update_play_session(self, session_id: str, moves: list[str]) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE play_sessions SET moves=?, updated_at=? WHERE id=?",
                (" ".join(moves), time.time(), session_id),
            )

    def get_play_session(self, session_id: str) -> Optional[dict]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM play_sessions WHERE id=?", (session_id,)).fetchone()
        return dict(row) if row else None

    # ---------------- human games as training feedback ----------------
    def _human_game_row(self, row: Optional[sqlite3.Row]) -> Optional[dict]:
        if row is None:
            return None
        d = dict(row)
        d["moves"] = d.get("moves", "").split() if d.get("moves") else []
        d["fens"] = _loads(d.pop("fens_json", None), [])
        d["analysis"] = _loads(d.pop("analysis_json", None), {})
        d["training"] = _loads(d.pop("training_json", None), {})
        d["human_won"] = None if d.get("human_won") is None else bool(d["human_won"])
        return d

    def save_human_game(
        self, session_id: str, run_id: str, game_type: str, checkpoint_id: Optional[str],
        human_color: int, style: str, moves: list[str], fens: list[str],
        result: str, termination: str, human_won: Optional[bool] = None,
    ) -> int:
        now = time.time()
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM human_games WHERE session_id=?", (session_id,)).fetchone()
            if row is not None:
                same_moves = (row["moves"] or "").split() == list(moves)
                same_meta = (row["result"] == result and row["termination"] == termination
                             and row["human_color"] == int(human_color) and row["checkpoint_id"] == checkpoint_id)
                if same_moves and same_meta:
                    return int(row["id"])
                conn.execute("DELETE FROM human_feedback_positions WHERE game_id=?", (row["id"],))
                conn.execute(
                    "UPDATE human_games SET run_id=?, game_type=?, checkpoint_id=?, human_color=?, style=?, "
                    "moves=?, fens_json=?, result=?, termination=?, plies=?, human_won=?, status='pending', "
                    "analysis_json='{}', training_json='{}', updated_at=? WHERE id=?",
                    (run_id, game_type, checkpoint_id, int(human_color), style, " ".join(moves),
                     json.dumps(fens), result, termination, len(moves),
                     None if human_won is None else (1 if human_won else 0), now, row["id"]),
                )
                return int(row["id"])
            cur = conn.execute(
                "INSERT INTO human_games(session_id, run_id, game_type, checkpoint_id, human_color, style, moves, "
                "fens_json, result, termination, plies, human_won, status, created_at, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (session_id, run_id, game_type, checkpoint_id, int(human_color), style, " ".join(moves),
                 json.dumps(fens), result, termination, len(moves),
                 None if human_won is None else (1 if human_won else 0), "pending", now, now),
            )
            return int(cur.lastrowid)

    def get_human_game(self, game_id: int) -> Optional[dict]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM human_games WHERE id=?", (int(game_id),)).fetchone()
        return self._human_game_row(row)

    def get_human_game_by_session(self, session_id: str) -> Optional[dict]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM human_games WHERE session_id=?", (session_id,)).fetchone()
        return self._human_game_row(row)

    def update_human_game(
        self, game_id: int, status: Optional[str] = None, analysis: Optional[dict] = None,
        training: Optional[dict] = None,
    ) -> None:
        with self.connect() as conn:
            row = conn.execute("SELECT analysis_json, training_json FROM human_games WHERE id=?", (int(game_id),)).fetchone()
            if row is None:
                return
            old_analysis = _loads(row["analysis_json"], {})
            old_training = _loads(row["training_json"], {})
            if analysis is not None:
                old_analysis.update(analysis)
            if training is not None:
                old_training.update(training)
            conn.execute(
                "UPDATE human_games SET status=COALESCE(?, status), analysis_json=?, training_json=?, updated_at=? WHERE id=?",
                (status, json.dumps(old_analysis), json.dumps(old_training), time.time(), int(game_id)),
            )

    def list_human_games(self, run_id: str, limit: int = 20, offset: int = 0) -> tuple[list[dict], int]:
        with self.connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM human_games WHERE run_id=?", (run_id,)).fetchone()[0]
            rows = conn.execute(
                "SELECT * FROM human_games WHERE run_id=? ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
                (run_id, int(limit), int(offset)),
            ).fetchall()
        out = []
        for row in rows:
            d = self._human_game_row(row)
            d["move_count"] = len(d["moves"])
            out.append(d)
        return out, int(total)

    def get_pending_human_games(self, run_id: Optional[str] = None) -> list[dict]:
        """Games that still need Stockfish analysis (status pending)."""
        with self.connect() as conn:
            if run_id:
                rows = conn.execute(
                    "SELECT * FROM human_games WHERE status='pending' AND run_id=? ORDER BY id ASC", (run_id,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM human_games WHERE status='pending' ORDER BY id ASC").fetchall()
        return [self._human_game_row(r) for r in rows]

    def get_human_games_ready_for_training(self, run_id: str) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT h.* FROM human_games h JOIN human_feedback_positions p ON p.game_id=h.id "
                "WHERE h.status='analyzed' AND p.run_id=? ORDER BY h.id ASC", (run_id,)
            ).fetchall()
        return [self._human_game_row(r) for r in rows]

    def insert_human_positions(self, game_id: int, run_id: str, positions: list[dict]) -> int:
        rows = []
        now = time.time()
        for p in positions:
            rows.append((
                int(game_id), run_id, int(p.get("ply", 0)), p.get("fen", ""), int(p.get("side_to_move", 0)),
                p.get("human_move", ""), p.get("human_san", ""), p.get("best_move"), p.get("best_san", ""),
                p.get("score_before"), p.get("score_after"), p.get("cp_loss", 0.0), p.get("quality", "good"),
                json.dumps(p.get("tags", [])), p.get("phase", "middlegame"), 1 if p.get("is_holdout") else 0,
                int(p.get("trained_count", 0)), now,
            ))
        with self.connect() as conn:
            conn.execute("DELETE FROM human_feedback_positions WHERE game_id=?", (int(game_id),))
            if rows:
                conn.executemany(
                    "INSERT INTO human_feedback_positions(game_id, run_id, ply, fen, side_to_move, human_move, "
                    "human_san, best_move, best_san, score_before, score_after, cp_loss, quality, tags_json, phase, "
                    "is_holdout, trained_count, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    rows,
                )
        return len(rows)

    def _human_position_row(self, row: sqlite3.Row) -> dict:
        d = dict(row)
        d["tags"] = _loads(d.pop("tags_json", None), [])
        d["is_holdout"] = bool(d.get("is_holdout"))
        return d

    def get_human_positions(
        self, run_id: str, game_id: Optional[int] = None, holdout: Optional[bool] = None,
    ) -> list[dict]:
        where = ["run_id=?"]
        params: list[Any] = [run_id]
        if game_id is not None:
            where.append("game_id=?")
            params.append(int(game_id))
        if holdout is not None:
            where.append("is_holdout=?")
            params.append(1 if holdout else 0)
        clause = " AND ".join(where)
        with self.connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM human_feedback_positions WHERE {clause} ORDER BY game_id ASC, ply ASC",
                params,
            ).fetchall()
        return [self._human_position_row(r) for r in rows]

    def mark_human_positions_trained(self, position_ids: list[int]) -> None:
        if not position_ids:
            return
        with self.connect() as conn:
            conn.executemany(
                "UPDATE human_feedback_positions SET trained_count=trained_count+1 WHERE id=?",
                [(int(pid),) for pid in position_ids],
            )

    def insert_human_feedback_update(self, data: dict) -> int:
        now = time.time()
        with self.connect() as conn:
            cur = conn.execute(
                "INSERT INTO human_feedback_updates(run_id, game_id, checkpoint_id, iteration, positions, "
                "train_positions, holdout_positions, steps, loss_before, loss_after, holdout_loss_before, "
                "holdout_loss_after, holdout_top1_before, holdout_top1_after, train_top1_before, train_top1_after, "
                "weight_sum, detail_json, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    data["run_id"], data.get("game_id"), data.get("checkpoint_id"), int(data.get("iteration", 0)),
                    int(data.get("positions", 0)), int(data.get("train_positions", 0)),
                    int(data.get("holdout_positions", 0)), int(data.get("steps", 0)),
                    data.get("loss_before"), data.get("loss_after"),
                    data.get("holdout_loss_before"), data.get("holdout_loss_after"),
                    data.get("holdout_top1_before"), data.get("holdout_top1_after"),
                    data.get("train_top1_before"), data.get("train_top1_after"),
                    data.get("weight_sum"), json.dumps(data.get("detail", {})), now,
                ),
            )
            return int(cur.lastrowid)

    def get_human_feedback_updates(self, run_id: str, limit: int = 20) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM human_feedback_updates WHERE run_id=? ORDER BY id DESC LIMIT ?",
                (run_id, int(limit)),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["detail"] = _loads(d.pop("detail_json", None), {})
            out.append(d)
        return out

    def human_feedback_summary(self, run_id: str) -> dict:
        with self.connect() as conn:
            # Human games are shared feedback data across runs; the active run
            # consumes them via its own positions and updates below.
            counts = conn.execute(
                "SELECT status, COUNT(*) c FROM human_games GROUP BY status"
            ).fetchall()
            pos = conn.execute(
                "SELECT COUNT(*) total, "
                "SUM(CASE WHEN is_holdout=0 THEN 1 ELSE 0 END) train, "
                "SUM(CASE WHEN is_holdout=1 THEN 1 ELSE 0 END) holdout, "
                "SUM(CASE WHEN is_holdout=0 AND trained_count>0 THEN 1 ELSE 0 END) trained "
                "FROM human_feedback_positions WHERE run_id=?", (run_id,)
            ).fetchone()
            quals = conn.execute(
                "SELECT quality, COUNT(*) c FROM human_feedback_positions WHERE run_id=? GROUP BY quality", (run_id,)
            ).fetchall()
            tag_rows = conn.execute(
                "SELECT tags_json FROM human_feedback_positions WHERE run_id=?", (run_id,)
            ).fetchall()
            latest_rows = conn.execute(
                "SELECT * FROM human_feedback_updates WHERE run_id=? ORDER BY id DESC LIMIT 5", (run_id,)
            ).fetchall()
            total_updates = conn.execute(
                "SELECT COUNT(*) c FROM human_feedback_updates WHERE run_id=?", (run_id,)
            ).fetchone()["c"]
        tags: dict[str, int] = {}
        for row in tag_rows:
            for tag in _loads(row["tags_json"], []):
                tags[tag] = tags.get(tag, 0) + 1
        by_status = {r["status"]: int(r["c"]) for r in counts}
        updates = []
        for row in latest_rows:
            d = dict(row)
            d.pop("detail_json", None)
            updates.append(d)
        return {
            "run_id": run_id,
            "games_total": sum(by_status.values()),
            "games_analyzed": sum(by_status.get(s, 0) for s in ("analyzed", "trained", "done")),
            "games_pending": by_status.get("pending", 0),
            "games_error": by_status.get("error", 0),
            "games_done": by_status.get("done", 0),
            "positions_total": int(pos["total"] or 0),
            "positions_train": int(pos["train"] or 0),
            "positions_holdout": int(pos["holdout"] or 0),
            "positions_trained": int(pos["trained"] or 0),
            "qualities": {r["quality"]: int(r["c"]) for r in quals},
            "tags": dict(sorted(tags.items(), key=lambda kv: (-kv[1], kv[0]))),
            "updates_total": int(total_updates),
            "last_update": updates[0] if updates else None,
            "recent_updates": updates,
        }

    # ---------------- solver / meta / backup ----------------
    def save_solver_result(self, run_id: Optional[str], result: dict) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO solver_results(run_id, created_at, result_json) VALUES (?,?,?)",
                (run_id, time.time(), json.dumps(result)),
            )

    def get_latest_solver_result(self, run_id: Optional[str] = None) -> Optional[dict]:
        with self.connect() as conn:
            if run_id:
                row = conn.execute(
                    "SELECT * FROM solver_results WHERE run_id=? ORDER BY id DESC LIMIT 1", (run_id,)
                ).fetchone()
            else:
                row = conn.execute("SELECT * FROM solver_results ORDER BY id DESC LIMIT 1").fetchone()
        if not row:
            return None
        d = dict(row)
        d["result"] = _loads(d.pop("result_json"), {})
        return d

    def set_meta(self, key: str, value: str) -> None:
        with self.connect() as conn:
            conn.execute("INSERT INTO meta(key, value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))

    def get_meta(self, key: str, default: Optional[str] = None) -> Optional[str]:
        with self.connect() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row["value"] if row else default

    def prune_backups(self, dest_dir: str | Path, keep: int = 2) -> int:
        """Keep only the newest automatic SQLite snapshots; never touch named backups."""
        folder = Path(dest_dir)
        auto = sorted(
            (p for p in folder.glob("tinychess-*.sqlite3")
             if re.fullmatch(r"tinychess-\d{8}-\d{6}\.sqlite3", p.name)),
            key=lambda p: p.name, reverse=True,
        )
        removed = 0
        for path in auto[max(1, int(keep)):]:
            try:
                path.unlink()
                removed += 1
            except OSError:
                pass
        return removed

    def backup(self, dest_dir: str | Path) -> Path:
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"tinychess-{time.strftime('%Y%m%d-%H%M%S')}.sqlite3"
        src = self.connect()
        dst = sqlite3.connect(str(dest))
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()
        self.set_meta("last_backup_at", str(time.time()))
        self.set_meta("last_backup_file", str(dest))
        self.prune_backups(dest_dir, keep=2)
        return dest

    def stats(self) -> dict:
        size = self.path.stat().st_size if self.path.exists() else 0
        wal = Path(str(self.path) + "-wal")
        if wal.exists():
            size += wal.stat().st_size
        last_backup_at = self.get_meta("last_backup_at")
        return {
            "db_bytes": size,
            "last_backup_at": float(last_backup_at) if last_backup_at else None,
            "last_backup_file": self.get_meta("last_backup_file"),
        }


__all__ = ["Database"]
