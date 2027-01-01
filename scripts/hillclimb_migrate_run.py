#!/usr/bin/env python3
"""Copy a verified candidate run from an isolated DB into the live DB.

The old runs, checkpoints and history in the target DB are never modified or
deleted.  Only an absent run id is inserted; checkpoint files are copied into
the target data/runs/<run_id>/ directory and paths are rewritten.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-data", required=True)
    ap.add_argument("--target-data", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--max-games", type=int, default=2000)
    ap.add_argument("--max-iteration", type=int, default=None,
                    help="only copy checkpoints/metrics/evals/games up to this iteration")
    args = ap.parse_args()

    src_root = Path(args.source_data).resolve()
    dst_root = Path(args.target_data).resolve()
    src_db = src_root / "tinychess.sqlite3"
    dst_db = dst_root / "tinychess.sqlite3"
    if not src_db.exists() or not dst_db.exists():
        print("source or target DB missing", file=sys.stderr)
        return 2
    src = sqlite3.connect(f"file:{src_db}?mode=ro", uri=True)
    src.row_factory = sqlite3.Row
    dst = sqlite3.connect(str(dst_db))
    dst.row_factory = sqlite3.Row
    if dst.execute("SELECT 1 FROM runs WHERE id=?", (args.run_id,)).fetchone():
        print(f"target run '{args.run_id}' already exists; aborting", file=sys.stderr)
        return 3
    run = src.execute("SELECT * FROM runs WHERE id=?", (args.run_id,)).fetchone()
    if run is None:
        print(f"source run '{args.run_id}' not found", file=sys.stderr)
        return 4

    src_run_dir = src_root / "runs" / args.run_id
    dst_run_dir = dst_root / "runs" / args.run_id
    if dst_run_dir.exists():
        print(f"target directory exists: {dst_run_dir}", file=sys.stderr)
        return 5
    dst_run_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_run_dir, dst_run_dir)
    old_prefix = str(src_root / "runs" / args.run_id)
    new_prefix = str(dst_run_dir)

    now = time.time()
    cfg = json.loads(run["config_json"])
    cfg["data_dir"] = str(dst_root.relative_to(Path.cwd())) if dst_root.is_relative_to(Path.cwd()) else str(dst_root)
    dst.execute(
        "INSERT INTO runs(id,name,created_at,config_json,reward_profile,status,notes) VALUES (?,?,?,?,?,?,?)",
        (run["id"], run["name"], run["created_at"], json.dumps(cfg), run["reward_profile"], "stopped",
         (run["notes"] or "") + " · verifizierter Hill-Climb-Kandidat, aus isolierter DB übernommen"),
    )

    max_it = args.max_iteration
    cp_where = "run_id=?" + (" AND iteration<=?" if max_it is not None else "")
    cp_params = (args.run_id, max_it) if max_it is not None else (args.run_id,)
    cps = src.execute(f"SELECT * FROM checkpoints WHERE {cp_where} ORDER BY rowid", cp_params).fetchall()
    for r in cps:
        path = r["path"].replace(old_prefix, new_prefix)
        # Timestamps of archived checkpoint files may already be gone; keep metadata.
        dst.execute(
            "INSERT INTO checkpoints(id,run_id,iteration,games_played,kind,path,created_at,metrics_json,is_best,archived,pinned) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (r["id"], r["run_id"], r["iteration"], r["games_played"], r["kind"], path,
             r["created_at"], r["metrics_json"], r["is_best"], r["archived"], r["pinned"]),
        )
    mcols = [c[1] for c in src.execute("PRAGMA table_info(metrics)") if c[1] != "id"]
    mrows = src.execute(f"SELECT * FROM metrics WHERE {cp_where} ORDER BY id", cp_params).fetchall()
    for r in mrows:
        dst.execute(f"INSERT INTO metrics({','.join(mcols)}) VALUES ({','.join('?' for _ in mcols)})",
                    [r[c] for c in mcols])
    ecols = [c[1] for c in src.execute("PRAGMA table_info(eval_results)") if c[1] != "id"]
    erows = src.execute(f"SELECT * FROM eval_results WHERE {cp_where} ORDER BY id", cp_params).fetchall()
    for r in erows:
        dst.execute(f"INSERT INTO eval_results({','.join(ecols)}) VALUES ({','.join('?' for _ in ecols)})",
                    [r[c] for c in ecols])
    # Copy only the newest games for dashboard playback/showcase; scalar metrics
    # and evaluation history are complete.
    gcols = [c[1] for c in src.execute("PRAGMA table_info(games)") if c[1] != "id"]
    games_where = "run_id=?" + (" AND iteration<=?" if max_it is not None else "")
    games_params = (args.run_id, max_it, max(0, int(args.max_games))) if max_it is not None else (args.run_id, max(0, int(args.max_games)))
    grows = src.execute(
        f"SELECT {','.join(gcols)} FROM games WHERE {games_where} ORDER BY id DESC LIMIT ?",
        games_params,
    ).fetchall()
    for r in reversed(grows):
        dst.execute(f"INSERT INTO games({','.join(gcols)}) VALUES ({','.join('?' for _ in gcols)})",
                    [r[c] for c in gcols])
    if max_it is not None:
        # The selected checkpoint is not the source run's newest one: drop
        # later checkpoint files only from the target copy and do not reuse a
        # resume_state.pt from a newer iteration. Source files stay untouched.
        keep_names = {Path(r["path"]).name for r in cps}
        cp_dir = dst_run_dir / "checkpoints"
        for f in cp_dir.glob("*"):
            if f.is_file() and f.name not in keep_names:
                f.unlink()
        stale_resume = dst_run_dir / "resume_state.pt"
        if stale_resume.exists():
            stale_resume.unlink()
    # Copy human feedback rows attached to this run if any exist.
    for table in ("human_feedback_positions", "human_feedback_updates"):
        try:
            cols = [c[1] for c in src.execute(f"PRAGMA table_info({table})") if c[1] != "id"]
            for r in src.execute(f"SELECT * FROM {table} WHERE run_id=?", (args.run_id,)):
                dst.execute(f"INSERT INTO {table}({','.join(cols)}) VALUES ({','.join('?' for _ in cols)})",
                            [r[c] for c in cols])
        except sqlite3.Error:
            pass
    dst.execute("DELETE FROM live_status WHERE run_id=?", (args.run_id,))
    dst.commit()
    missing = []
    for r in dst.execute("SELECT id,path,archived FROM checkpoints WHERE run_id=?", (args.run_id,)):
        if not r["archived"] and not Path(r["path"]).exists():
            missing.append(r["id"])
    dst.close()
    src.close()
    print(json.dumps({
        "run_id": args.run_id,
        "checkpoints": len(cps),
        "metrics": len(mrows),
        "eval_results": len(erows),
        "games_copied": len(grows),
        "max_iteration": max_it,
        "target_dir": str(dst_run_dir),
        "missing_active_checkpoint_files": missing,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
