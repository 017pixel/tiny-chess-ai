#!/usr/bin/env python3
"""Isolated rollout-pool throughput probe for the 8x8 hill-climb.

This only collects self-play games; it does not write to the training DB and
does not update weights.  Used to choose safe worker counts / batch sizes for
parallel candidate runs on the T4 host.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from tinychess.chess8.network import load_checkpoint  # noqa: E402
from tinychess.chess8.rollout_pool import RolloutPool  # noqa: E402
from tinychess.config import TrainConfig  # noqa: E402
from tinychess.rewards import get_profile  # noqa: E402


def rss_mb() -> float:
    return int(Path("/proc/self/status").read_text().split("VmRSS:")[1].split()[0]) / 1024.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/chess_potential.json")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--pool-checkpoints", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--games", type=int, default=256)
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--parallel-games", type=int, default=32)
    ap.add_argument("--max-pool", type=int, default=4)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    torch.set_num_threads(2)
    cfg = TrainConfig.load(args.config)
    cfg.rollout_workers = args.workers
    cfg.rollout_device = args.device
    cfg.games_per_iter = args.games
    cfg.parallel_games = args.parallel_games
    cfg.pool_size = args.max_pool
    profile = get_profile(cfg.reward_profile)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint(args.checkpoint, device)
    pool_models = []
    for path in args.pool_checkpoints[: args.max_pool]:
        m, _ = load_checkpoint(path, device)
        pool_models.append((f"bench-{len(pool_models)}", m))

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        free0, total = torch.cuda.mem_get_info(0)
    else:
        free0, total = 0, 0
    t_init = time.time()
    pool = RolloutPool(
        cfg, profile, model, workers=args.workers, max_pool=args.max_pool,
        worker_device=args.device,
    )
    init_s = time.time() - t_init
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        free1, _ = torch.cuda.mem_get_info(0)
    else:
        free1 = 0

    results = []
    try:
        pool.sync_learner(model)
        entries = pool.sync_pool(pool_models)
        for it in range(1, args.iters + 1):
            t0 = time.time()
            batch, games, aborted = pool.collect(
                iteration=it, games_before=(it - 1) * args.games,
                target_games=args.games, checkpoint_id=None,
                run_id="bench-rollout", pool_entries=entries,
            )
            dt = time.time() - t0
            plies = sum(int(g["plies"]) for g in games)
            results.append({
                "iteration": it, "seconds": round(dt, 3),
                "games": len(games), "games_per_s": round(len(games) / max(dt, 1e-6), 2),
                "plies_per_s": round(plies / max(dt, 1e-6), 1),
                "samples": int(len(batch["actions"])),
                "samples_per_s": round(int(len(batch["actions"])) / max(dt, 1e-6), 1),
                "aborted": bool(aborted),
            })
    finally:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            free2, _ = torch.cuda.mem_get_info(0)
        else:
            free2 = 0
        pool.close()

    out = {
        "workers": args.workers,
        "device": args.device,
        "games": args.games,
        "parallel_games": args.parallel_games,
        "max_pool": args.max_pool,
        "pool_entries": len(pool_models),
        "init_s": round(init_s, 2),
        "gpu_total_gb": round(total / 1e9, 2),
        "gpu_used_after_pool_gb": round((free0 - free1) / 1e9, 2) if total else None,
        "gpu_used_after_collect_gb": round((free0 - free2) / 1e9, 2) if total else None,
        "parent_rss_mb": round(rss_mb(), 1),
        "results": results,
    }
    text = json.dumps(out, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
