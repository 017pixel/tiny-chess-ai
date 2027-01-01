"""Command line interface for Tiny Chess AI."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

from .config import TrainConfig, default_config_path
from .encoding import action_index, encode_position, index_to_action, legal_mask
from .evaluate import (
    ANCHOR_LABELS, ANCHOR_ORDER, evaluate_suite, run_duel,
)
from .network import load_checkpoint
from .rewards import PROFILES, get_profile

log = logging.getLogger("tinychess")


def _data_dir(args) -> Path:
    raw = getattr(args, "data_dir", None) or os.environ.get("TINYCHESS_DATA_DIR")
    base = Path(__file__).resolve().parent.parent / "data"
    return Path(raw).resolve() if raw else base


def _load_cfg(args) -> TrainConfig:
    if getattr(args, "config", None):
        cfg = TrainConfig.load(args.config)
    elif default_config_path().exists():
        cfg = TrainConfig.load(default_config_path())
    else:
        cfg = TrainConfig()
    if getattr(args, "data_dir", None):
        cfg.data_dir = str(Path(args.data_dir).resolve())
    for name in ("reward_profile", "device", "parallel_games", "games_per_iter", "max_iterations",
                 "learning_rate", "eval_every_iters", "channels", "blocks", "run_name", "seed",
                 "max_plies", "game_type"):
        val = getattr(args, name, None)
        if val is not None:
            setattr(cfg, name, val)
    if getattr(args, "no_eval", False):
        cfg.eval_every_iters = 10**9
        cfg.eval_games_minimax4 = 0
        cfg.eval_games_minimax2 = 0
        cfg.eval_games_random = 0
        cfg.eval_games_greedy = 0
    return cfg


def _db(args):
    from .storage import Database
    data_dir = _data_dir(args)
    return Database(data_dir / "tinychess.sqlite3")


def cmd_train(args) -> int:
    from .trainer import install_signal_handlers, sanitize_id
    cfg = _load_cfg(args)
    run_id = sanitize_id(args.run_id or cfg.run_name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if cfg.game_type == "chess":
        from .chess8.trainer import ChessTrainer
        log.info("starting 8x8 chess training run=%s profile=%s", run_id, cfg.reward_profile)
        trainer = ChessTrainer(cfg, run_id=run_id, fresh=args.fresh)
    else:
        from .trainer import Trainer
        log.info("starting Tiny Chess training run=%s profile=%s", run_id, cfg.reward_profile)
        trainer = Trainer(cfg, run_id=run_id, fresh=args.fresh)
    install_signal_handlers(trainer)
    trainer.run()
    return 0


def cmd_status(args) -> int:
    db = _db(args)
    runs = db.list_runs()
    now = time.time()
    if not runs:
        print("no runs yet")
        return 0
    print(f"{'run':34} {'status':10} {'profile':12} {'games':>8} {'checkpoints':>11}  heartbeat")
    for r in runs:
        cps = db.get_checkpoints(r["id"])
        live = db.get_live(r["id"])
        hb = f"{now - live['heartbeat']:5.1f}s ago ({live['status']})" if live else "never"
        latest_cp = cps[-1] if cps else None
        games = latest_cp["games_played"] if latest_cp else 0
        print(f"{r['id']:34} {r['status']:10} {r['reward_profile']:12} {games:8d} {len(cps):11d}  {hb}")
    run_id = args.run_id or runs[0]["id"]
    evals = db.get_latest_evals(run_id)
    if evals:
        print(f"\nlatest evaluation for {run_id}:")
        for e in evals:
            print(f"  {e['opponent']:12} score={e['score']:.3f} elo={e['elo']:7.1f} "
                  f"W/D/L={e['wins']}/{e['draws']}/{e['losses']} games={e['games']}")
    elite = [c for c in db.get_checkpoints(run_id) if c.get("is_best")]
    if elite:
        b = elite[0]
        print(f"best checkpoint: {b['id']} (games={b['games_played']}, composite={b['metrics'].get('eval_composite')})")
    return 0


def cmd_eval(args) -> int:
    cfg = _load_cfg(args)
    db = _db(args)
    cps = db.get_checkpoints(args.run_id) if args.run_id else []
    cp = db.get_checkpoint(args.checkpoint) if args.checkpoint else (cps[-1] if cps else None)
    if cp is None:
        print("checkpoint not found; pass --checkpoint or a run id with checkpoints", file=sys.stderr)
        return 2
    import torch
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    run = db.get_run(cp["run_id"])
    run_cfg = (run or {}).get("config", {}) or {}
    if run_cfg.get("game_type") == "chess":
        from .chess8.evaluate import ANCHOR_LABELS as CHESS_ANCHOR_LABELS
        from .chess8.evaluate import evaluate_suite as evaluate_chess_suite
        from .chess8.network import load_checkpoint as load_chess_checkpoint
        if args.games_random is not None:
            cfg.eval_games_random = args.games_random
        if args.games_greedy is not None:
            cfg.eval_games_greedy = args.games_greedy
        if args.games_minimax2 is not None:
            cfg.eval_games_minimax2 = args.games_minimax2
        if args.games_minimax4 is not None:
            cfg.eval_games_minimax4 = args.games_minimax4
        if args.skip_minimax4:
            cfg.eval_games_minimax4 = 0
        model, _ = load_chess_checkpoint(cp["path"], device)
        results = evaluate_chess_suite(db, model, cfg, cp["run_id"], cp["id"], cp["iteration"], device,
                                       include_minimax3=not args.skip_minimax4)
        labels = CHESS_ANCHOR_LABELS
    else:
        model, _ = load_checkpoint(cp["path"], device)
        if args.games_random is not None:
            cfg.eval_games_random = args.games_random
        if args.games_greedy is not None:
            cfg.eval_games_greedy = args.games_greedy
        if args.games_minimax2 is not None:
            cfg.eval_games_minimax2 = args.games_minimax2
        if args.games_minimax4 is not None:
            cfg.eval_games_minimax4 = args.games_minimax4
        if args.skip_minimax4:
            cfg.eval_games_minimax4 = 0
        results = evaluate_suite(db, model, cfg, cp["run_id"], cp["id"], cp["iteration"], device,
                                 include_minimax4=not args.skip_minimax4)
        labels = ANCHOR_LABELS
    print(f"checkpoint {cp['id']}:")
    for r in results:
        print(f"  {labels.get(r['opponent'], r['opponent']):14} score={r['score']:.3f} "
              f"elo={r['elo']:7.1f} W/D/L={r['wins']}/{r['draws']}/{r['losses']} "
              f"white={r['by_color']['white']} black={r['by_color']['black']}")
    return 0


def cmd_duel(args) -> int:
    db = _db(args)
    cp_a = db.get_checkpoint(args.checkpoint_a)
    cp_b = db.get_checkpoint(args.checkpoint_b)
    if not cp_a or not cp_b:
        print("both checkpoints must exist in the database", file=sys.stderr)
        return 2
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    run_a = db.get_run(cp_a["run_id"]) or {}
    if (run_a.get("config") or {}).get("game_type") == "chess":
        from .chess8.evaluate import run_duel as run_chess_duel
        from .chess8.network import load_checkpoint as load_chess_checkpoint
        model_a, _ = load_chess_checkpoint(cp_a["path"], device)
        model_b, _ = load_chess_checkpoint(cp_b["path"], device)
        max_plies = int((run_a.get("config") or {}).get("max_plies", 0) or 0)
        summary = run_chess_duel(model_a, cp_a["id"], model_b, cp_b["id"], args.games, device,
                                 max_plies=max_plies)
    else:
        model_a, _ = load_checkpoint(cp_a["path"], device)
        model_b, _ = load_checkpoint(cp_b["path"], device)
        summary = run_duel(model_a, cp_a["id"], model_b, cp_b["id"], args.games, device)
    print(json.dumps({
        "a": cp_a["id"], "b": cp_b["id"], "games": summary["games"],
        "wins": summary["wins"], "draws": summary["draws"], "losses": summary["losses"],
        "score": round(summary["score"], 4), "elo": round(summary["elo"], 1),
        "avg_plies": round(summary["avg_plies"], 2), "by_color": summary["by_color"],
    }, indent=2))
    return 0


def cmd_solve(args) -> int:
    from .solver import Solver
    db = _db(args) if not args.no_store else None
    solver = Solver(time_limit=args.time_limit, max_depth=args.max_depth)
    result = solver.solve().to_dict()
    if args.compare_checkpoint and db is not None:
        cp = db.get_checkpoint(args.compare_checkpoint)
        if cp:
            import torch
            from .rules import initial_position, legal_moves, move_to_uci
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model, _ = load_checkpoint(cp["path"], device)
            pos = initial_position()
            moves = legal_moves(pos)
            mask = legal_mask(moves)
            x = torch.from_numpy(encode_position(pos, 1)).unsqueeze(0).to(device)
            mask_t = torch.from_numpy(mask).unsqueeze(0).to(device)
            with torch.inference_mode():
                logits, value = model(x)
            masked = logits.masked_fill(~mask_t, -1e9)
            action = int(masked.argmax(dim=-1).item())
            best = index_to_action(action)
            probs = torch.softmax(masked, dim=-1)[0, action].item()
            result["model_comparison"] = {
                "checkpoint": cp["id"],
                "model_move": move_to_uci(best),
                "model_probability": round(float(probs), 4),
                "solver_move": result.get("best_move"),
                "matches": move_to_uci(best) == result.get("best_move"),
                "value_white_perspective": round(float(value.item()), 4),
                "solver_score": result.get("score"),
            }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if db is not None:
        db.save_solver_result(args.run_id, result)
    return 0


def cmd_solver_compare(args) -> int:
    db = _db(args)
    db_res = db.get_latest_solver_result(args.run_id)
    if not db_res:
        print("no solver result stored; run solve first", file=sys.stderr)
        return 2
    result = db_res["result"]
    cp = db.get_checkpoint(args.checkpoint) if args.checkpoint else None
    if cp is None and args.run_id:
        cps = db.get_checkpoints(args.run_id)
        cp = next((c for c in reversed(cps) if c.get("is_best")), cps[-1] if cps else None)
    if cp is None:
        print("checkpoint not found", file=sys.stderr)
        return 2
    import torch
    from .rules import initial_position, legal_moves, move_to_uci
    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    model, _ = load_checkpoint(cp["path"], device)
    pos = initial_position()
    moves = legal_moves(pos)
    mask = legal_mask(moves)
    x = torch.from_numpy(encode_position(pos, 1)).unsqueeze(0).to(device)
    mask_t = torch.from_numpy(mask).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits, value = model(x)
    masked = logits.masked_fill(~mask_t, -1e9)
    action = int(masked.argmax(dim=-1).item())
    prob = torch.softmax(masked, dim=-1)[0, action].item()
    best = index_to_action(action)
    result = dict(result)
    result["model_comparison"] = {
        "checkpoint": cp["id"],
        "model_move": move_to_uci(best),
        "model_probability": round(float(prob), 4),
        "solver_move": result.get("best_move"),
        "matches": move_to_uci(best) == result.get("best_move"),
        "value_white_perspective": round(float(value.item()), 4),
        "solver_score": result.get("score"),
    }
    db.save_solver_result(args.run_id, result)
    print(json.dumps(result["model_comparison"], indent=2))
    return 0


def cmd_profiles(args) -> int:
    for p in PROFILES.values():
        print(f"{p.name:12} {p.label:14} alpha {p.alpha_start}->{p.alpha_end}  {p.description}")
        print(f"             weights={p.weights}")
    return 0


def cmd_backup(args) -> int:
    db = _db(args)
    dest = db.backup(_data_dir(args) / "backups")
    print(f"backup written: {dest}")
    return 0


def cmd_serve(args) -> int:
    import uvicorn
    from .web.app import create_app
    data_dir = _data_dir(args)
    app = create_app(data_dir)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info", access_log=False, timeout_graceful_shutdown=3)
    return 0


def cmd_benchmark(args) -> int:
    import torch
    from .network import TinyChessNet
    from .selfplay import Collector
    from .rewards import get_profile
    from .rules import initial_position, perft
    t = time.time()
    nodes = perft(initial_position(), args.perft_depth)
    print(f"perft({args.perft_depth}) = {nodes} in {time.time() - t:.3f}s")
    cfg = TrainConfig(parallel_games=args.parallel, games_per_iter=args.games, reward_profile="classic")
    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    model = TinyChessNet(channels=cfg.channels, blocks=cfg.blocks).to(device)
    col = Collector(cfg, get_profile("classic"), model, device, seed=1)
    t = time.time()
    batch, games = col.collect(args.games, 1, 0, None, "bench", None)
    dt = time.time() - t
    print(f"collected {len(games)} games, {len(batch['actions'])} actions in {dt:.2f}s = {len(games)/dt:.1f} games/s")
    print(f"avg plies = {sum(g['plies'] for g in games)/max(len(games),1):.1f}")
    return 0


def cmd_benchmark_chess(args) -> int:
    import json
    import torch
    from .chess8.benchmark import run_benchmark
    from .chess8.network import load_checkpoint as load_chess_checkpoint
    db = _db(args)
    cp = db.get_checkpoint(args.checkpoint) if args.checkpoint else None
    run_id = args.run_id
    if cp is None:
        if not run_id:
            runs = [r for r in db.list_runs() if (r.get("config") or {}).get("game_type") == "chess"]
            if not runs:
                print("no 8x8 chess run found", file=sys.stderr)
                return 2
            run_id = runs[-1]["id"]
        if args.checkpoint and not run_id:
            run_id = cp["run_id"]
        if args.use_latest:
            cp = db.latest_checkpoint(run_id)
        else:
            cp = db.best_checkpoint(run_id) or db.latest_checkpoint(run_id)
    if cp is None:
        print("checkpoint not found", file=sys.stderr)
        return 2
    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    model, _ = load_chess_checkpoint(cp["path"], device)
    result = run_benchmark(
        model, device, label=args.label or cp["id"], checkpoint_id=cp["id"], run_id=cp["run_id"],
        games_random=args.games_random, games_greedy=args.games_greedy,
        games_minimax2=args.games_minimax2, games_minimax4=args.games_minimax4,
        games_stockfish=args.games_stockfish, stockfish_depth=args.stockfish_depth,
        tactical_depth=args.tactical_depth, max_plies=args.max_plies, seed=args.seed,
        output_dir=args.output_dir or (_data_dir(args) / "benchmarks"),
        include_holdout=not args.no_holdout,
    )
    print(json.dumps({
        "path": result.get("path"), "checkpoint_id": result["checkpoint_id"],
        "composite": result["composite"], "composite_lb": result["composite_lb"],
        "anchors": [{k: r.get(k) for k in ("opponent", "games", "wins", "draws", "losses", "score", "ci_low", "ci_high")} for r in result["anchors"]],
        "tactical": result["tactical"]["summary"],
        "tactical_categories": result["tactical"]["categories"],
        "tactical_holdout": (result.get("tactical_holdout") or {}).get("summary"),
        "duration_s": result["duration_s"],
    }, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tinychess", description="Tiny Chess AI research CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="train or resume a run")
    p.add_argument("--config", default=None)
    p.add_argument("--run-id", default=None)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--reward-profile", choices=list(PROFILES), default=None)
    p.add_argument("--fresh", action="store_true", help="ignore existing state for this run id")
    p.add_argument("--max-iterations", type=int, default=None)
    p.add_argument("--games-per-iter", type=int, default=None)
    p.add_argument("--parallel-games", type=int, default=None)
    p.add_argument("--learning-rate", type=float, default=None)
    p.add_argument("--channels", type=int, default=None)
    p.add_argument("--blocks", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--no-eval", action="store_true", help="skip periodic evaluations (benchmarking)")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("status", help="show runs, evaluation and best checkpoint")
    p.add_argument("--run-id", default=None)
    p.add_argument("--data-dir", default=None)
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("eval", help="evaluate a checkpoint against fixed anchors")
    p.add_argument("--config", default=None)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--run-id", default=None)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--games-random", type=int, default=None)
    p.add_argument("--games-greedy", type=int, default=None)
    p.add_argument("--games-minimax2", type=int, default=None)
    p.add_argument("--games-minimax4", type=int, default=None)
    p.add_argument("--skip-minimax4", action="store_true")
    p.add_argument("--device", default=None)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("duel", help="play a direct match between two checkpoints")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--checkpoint-a", required=True)
    p.add_argument("--checkpoint-b", required=True)
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--device", default="cuda")
    p.set_defaults(func=cmd_duel)

    p = sub.add_parser("solve", help="run the reference solver on the start position")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--run-id", default=None)
    p.add_argument("--time-limit", type=float, default=60.0)
    p.add_argument("--max-depth", type=int, default=40)
    p.add_argument("--no-store", action="store_true")
    p.add_argument("--compare-checkpoint", default=None)
    p.set_defaults(func=cmd_solve)

    p = sub.add_parser("solver-compare", help="compare the best checkpoint with the stored solver result")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--run-id", required=True)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--device", default="cuda")
    p.set_defaults(func=cmd_solver_compare)

    p = sub.add_parser("profiles", help="list reward profiles")
    p.set_defaults(func=cmd_profiles)

    p = sub.add_parser("backup", help="write a SQLite snapshot")
    p.add_argument("--data-dir", default=None)
    p.set_defaults(func=cmd_backup)

    p = sub.add_parser("serve", help="run the web dashboard (FastAPI)")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("benchmark", help="measure perft and self-play throughput")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--games", type=int, default=64)
    p.add_argument("--parallel", type=int, default=32)
    p.add_argument("--perft-depth", type=int, default=5)
    p.add_argument("--device", default="cuda")
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("benchmark-chess", help="benchmark an 8x8 checkpoint on unseen anchors and tactics")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--run-id", default=None)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--use-latest", action="store_true")
    p.add_argument("--label", default=None)
    p.add_argument("--games-random", type=int, default=20)
    p.add_argument("--games-greedy", type=int, default=20)
    p.add_argument("--games-minimax2", type=int, default=8)
    p.add_argument("--games-minimax4", type=int, default=4)
    p.add_argument("--games-stockfish", type=int, default=4)
    p.add_argument("--stockfish-depth", type=int, default=2)
    p.add_argument("--tactical-depth", type=int, default=8)
    p.add_argument("--max-plies", type=int, default=200)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--no-holdout", action="store_true", help="skip the independent 64-position final holdout")
    p.add_argument("--device", default="cuda")
    p.set_defaults(func=cmd_benchmark_chess)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
