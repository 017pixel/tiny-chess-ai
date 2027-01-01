"""Unseen-position benchmarks for 8x8 checkpoints.

The benchmark combines three independent views:

* anchor matches (random, material-greedy, shallow minimax) with both colours,
* short matches against a bounded Stockfish reference engine, and
* a fixed suite of unseen tactical positions (queen-for-pawn traps, pins,
  forks, mate threats, opening, middlegame and endgame) scored against
  Stockfish's best move.

All games and reference analyses run deterministically and bounded so the same
checkpoint can be compared before and after a training change.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import chess
import numpy as np
import torch

from ..config import TrainConfig
from ..storage import Database
from .encoding import encode_board, index_to_action, legal_mask
from .evaluate import (
    ANCHOR_ORDER, EVALUATION_OPENINGS, composite_lower_bound, composite_score,
    evaluate_vs_opponent,
)
from .network import ChessNet
from .reference import ReferenceEngine
from .rules import terminal_for

# Fixed, unseen tactical positions.  Categories are deliberately small and
# hand-checked; they are never taken from training or human games.
TACTICAL_SUITE: list[dict] = [
    {
        "id": "qfp-e2d5", "category": "queen_for_pawn",
        "fen": "4k3/8/2p5/3p4/8/8/3Q4/4K3 w - - 0 1",
        "trap_moves": ["d2d5"], "note": "Qxd5?? cxd5 verliert die Dame für einen Bauern",
    },
    {
        "id": "qfp-black-d4", "category": "queen_for_pawn",
        "fen": "4k3/3q4/8/8/3P4/2P5/8/4K3 b - - 0 1",
        "trap_moves": ["d7d4"], "note": "Schwarz: Qxd4?? cxd4 verliert die Dame für einen Bauern",
    },
    {
        "id": "pin-rook", "category": "pin",
        "fen": "4k3/8/8/4n3/8/8/4R3/4K3 w - - 0 1",
        "expected_best_any": ["e2e5"],
        "note": "Der gefesselte Springer e5 kann geschlagen werden",
    },
    {
        "id": "pin-pawn-capture", "category": "pin",
        "fen": "4k3/8/8/4n3/3P4/8/4R3/4K3 w - - 0 1",
        "expected_best_any": ["d4e5"],
        "note": "Gefesselter Springer e5 wird vom Bauern geschlagen",
    },
    {
        "id": "fork-knight", "category": "fork",
        "fen": "r3k3/8/4N3/8/8/8/8/4K3 w - - 0 1",
        "expected_best_any": ["e6c7"],
        "note": "Nc7+ gabelt König und Turm",
    },
    {
        "id": "fork-check", "category": "fork",
        "fen": "2q3k1/8/6N1/8/8/8/8/4K3 w - - 0 1",
        "expected_best_any": ["g6e7"],
        "note": "Ne7+ gabelt König g8 und Dame c8",
    },
    {
        "id": "mate-backrank", "category": "mate_threat",
        "fen": "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",
        "expected_best_any": ["a1a8"],
        "note": "Ra8# nutzt die Mattdrohung auf der Grundreihe",
    },
    {
        "id": "mate-defend", "category": "mate_threat",
        "fen": "6k1/5ppp/8/8/8/8/1r3PPP/6K1 w - - 0 1",
        "note": "Grundreihenmatt droht, Weiß braucht Luft für den König",
    },
    {
        "id": "opening-italian", "category": "opening",
        "fen": "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        "note": "Italienische Eröffnung, Entwicklung und Zentrum",
    },
    {
        "id": "opening-queens", "category": "opening",
        "fen": "rnbqkb1r/ppp1pppp/5n2/3p4/2PP4/8/PP2PPPP/RNBQKBNR w KQkq - 2 3",
        "note": "Damengambit, Bauernstruktur und Entwicklung",
    },
    {
        "id": "middlegame-italian", "category": "middlegame",
        "fen": "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7",
        "note": "Mittelspiel mit beidseitiger Rochade",
    },
    {
        "id": "middlegame-tactics", "category": "middlegame",
        "fen": "r2q1rk1/pp1bbppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R1BQ1RK1 w - - 0 9",
        "note": "Ruhiges Mittelspiel, Figurensicherheit prüfen",
    },
    {
        "id": "endgame-pawn", "category": "endgame",
        "fen": "8/4k3/8/4K3/4P3/8/8/8 w - - 0 1",
        "note": "Bauernendgame, Opposition und Umwandlung",
    },
    {
        "id": "endgame-rook", "category": "endgame",
        "fen": "8/8/8/4k3/8/8/4K3/4R3 w - - 0 1",
        "note": "Turmendgame, Schnitt und Königssicherheit",
    },
]

CATEGORY_LABELS = {
    "queen_for_pawn": "Dame für Bauer",
    "pin": "Fesselung",
    "fork": "Gabel",
    "mate_threat": "Mattdrohung",
    "opening": "Eröffnung",
    "middlegame": "Mittelspiel",
    "endgame": "Endspiel",
    "all": "Gesamt",
}


def _policy_move(model: ChessNet, device: torch.device, board: chess.Board) -> chess.Move:
    moves = list(board.legal_moves)
    if not moves:
        raise ValueError("no legal moves")
    x = torch.from_numpy(encode_board(board)).unsqueeze(0).to(device)
    mask = torch.from_numpy(legal_mask(moves)).unsqueeze(0).to(device)
    model.eval()
    with torch.inference_mode():
        logits, _ = model(x)
    action = int(logits.masked_fill(~mask, -1e9).argmax(dim=-1).item())
    move = index_to_action(action)
    if not bool(mask[0, action]) or move not in moves:
        raise RuntimeError(f"model chose illegal action {action} for position {board.fen()}")
    return move


def _play_stockfish_game(
    model: ChessNet,
    device: torch.device,
    engine: ReferenceEngine,
    model_white: bool,
    max_plies: int = 100,
) -> dict:
    board = chess.Board()
    plies = 0
    while plies < max_plies:
        if board.turn == chess.WHITE:
            model_turn = model_white
        else:
            model_turn = not model_white
        if model_turn:
            move = _policy_move(model, device, board)
        else:
            move = engine.best_move(board)
        if move not in board.legal_moves:
            raise RuntimeError(f"illegal move {move} in Position {board.fen()}")
        board.push(move)
        plies += 1
        term = terminal_for(board, max_plies)
        if term is not None:
            break
    term = terminal_for(board, max_plies)
    result = term.result if term is not None else "1/2-1/2"
    model_won = (result == "1-0" and model_white) or (result == "0-1" and not model_white)
    model_lost = (result == "1-0" and not model_white) or (result == "0-1" and model_white)
    return {
        "result": result,
        "termination": term.reason if term is not None else "ply_cap",
        "plies": plies,
        "model_won": bool(model_won),
        "model_lost": bool(model_lost),
    }


def benchmark_vs_stockfish(
    model: ChessNet,
    device: torch.device,
    games: int = 4,
    depth: int = 2,
    max_plies: int = 100,
) -> dict:
    games = max(2, int(games or 2) // 2 * 2)
    records = []
    engine = ReferenceEngine(depth=depth, time_limit=0.0, threads=1, hash_mb=32)
    try:
        for i in range(games):
            model_white = i % 2 == 0
            rec = _play_stockfish_game(model, device, engine, model_white, max_plies=max_plies)
            rec["model_color"] = "white" if model_white else "black"
            records.append(rec)
    finally:
        engine.close()
    wins = sum(1 for r in records if r["model_won"])
    losses = sum(1 for r in records if r["model_lost"])
    draws = len(records) - wins - losses
    by_color = {
        "white": {
            "wins": sum(1 for r in records if r["model_color"] == "white" and r["model_won"]),
            "draws": sum(1 for r in records if r["model_color"] == "white" and not r["model_won"] and not r["model_lost"]),
            "losses": sum(1 for r in records if r["model_color"] == "white" and r["model_lost"]),
        },
        "black": {
            "wins": sum(1 for r in records if r["model_color"] == "black" and r["model_won"]),
            "draws": sum(1 for r in records if r["model_color"] == "black" and not r["model_won"] and not r["model_lost"]),
            "losses": sum(1 for r in records if r["model_color"] == "black" and r["model_lost"]),
        },
    }
    return {
        "opponent": "stockfish",
        "label": f"Stockfish T{depth}",
        "games": len(records),
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score": (wins + 0.5 * draws) / max(len(records), 1),
        "win_rate": wins / max(len(records), 1),
        "by_color": by_color,
        "avg_plies": float(np.mean([r["plies"] for r in records])) if records else 0.0,
        "depth": depth,
        "records": records,
    }


def evaluate_tactics(
    model: ChessNet,
    device: torch.device,
    depth: int = 8,
    time_limit: float = 0.0,
    suite: Optional[list[dict]] = None,
) -> dict:
    engine = ReferenceEngine(depth=depth, time_limit=time_limit, threads=1, hash_mb=32)
    results = []
    items = suite if suite is not None else TACTICAL_SUITE
    try:
        for item in items:
            board = chess.Board(item["fen"])
            legal = list(board.legal_moves)
            before = engine.analyse(board)
            best_uci = before["best_move"]
            if not best_uci or chess.Move.from_uci(best_uci) not in legal:
                raise RuntimeError(f"reference engine returned no legal move for {item['id']}")
            best_move = chess.Move.from_uci(best_uci)
            chosen = _policy_move(model, device, board)
            chosen_uci = chosen.uci()
            board.push(chosen)
            score_before = int(before["score"])
            if before.get("mate") is not None:
                score_before = 20000 if before["mate"] > 0 else -20000
            if board.is_checkmate():
                score_after = 20000
            elif board.is_game_over():
                score_after = 0
            else:
                after = engine.analyse(board)
                # Both scores are from the mover's perspective.
                score_after = -int(after["score"])
                if after.get("mate") is not None:
                    score_after = 20000 if after["mate"] < 0 else -20000
            cp_loss = max(0, score_before - score_after)
            # Compare the top-3 policy actions with the reference move.
            x = torch.from_numpy(encode_board(chess.Board(item["fen"]))).unsqueeze(0).to(device)
            mask = torch.from_numpy(legal_mask(legal)).unsqueeze(0).to(device)
            model.eval()
            with torch.inference_mode():
                logits, _ = model(x)
            legal_actions = torch.nonzero(mask[0], as_tuple=False).flatten()
            k = min(3, int(legal_actions.numel()))
            legal_logits = logits[0, legal_actions]
            top_local = legal_logits.topk(k).indices.tolist()
            top_actions = [int(legal_actions[i]) for i in top_local]
            top3 = [index_to_action(a).uci() for a in top_actions]
            trap_moves = set(item.get("trap_moves", []))
            expected_any = set(item.get("expected_best_any", []))
            avoid = set(item.get("avoid_moves", []))
            trap_blunder = chosen_uci in trap_moves
            pattern_ok = True
            if expected_any:
                pattern_ok = chosen_uci in expected_any
            elif avoid:
                pattern_ok = chosen_uci not in avoid
            results.append({
                "id": item["id"],
                "category": item["category"],
                "fen": item["fen"],
                "note": item.get("note", ""),
                "best_move": best_uci,
                "chosen_move": chosen_uci,
                "top3": top3,
                "cp_loss": int(cp_loss),
                "quality": (
                    "best" if chosen_uci == best_uci or cp_loss <= 10 else
                    "good" if cp_loss < 50 else
                    "inaccuracy" if cp_loss < 100 else
                    "mistake" if cp_loss < 250 else "blunder"
                ),
                "top1_match": chosen_uci == best_uci,
                "top3_match": best_uci in top3,
                "trap_blunder": bool(trap_blunder),
                "pattern_ok": bool(pattern_ok),
                "puzzle_id": item.get("puzzle_id"),
                "rating": item.get("rating"),
                "solution_first_move": item.get("solution_first_move"),
                "solution_match": (chosen_uci == item.get("solution_first_move")) if item.get("solution_first_move") else None,
                "themes": item.get("themes"),
            })
    finally:
        engine.close()

    def _summary(rows: list[dict]) -> dict:
        n = len(rows)
        if not n:
            return {"positions": 0}
        return {
            "positions": n,
            "top1_match": sum(1 for r in rows if r["top1_match"]) / n,
            "top3_match": sum(1 for r in rows if r["top3_match"]) / n,
            "mean_cp_loss": float(np.mean([r["cp_loss"] for r in rows])),
            "blunder_rate": sum(1 for r in rows if r["quality"] == "blunder") / n,
            "mistake_rate": sum(1 for r in rows if r["quality"] in ("mistake", "blunder")) / n,
            "trap_blunders": sum(1 for r in rows if r["trap_blunder"]),
            "pattern_ok_rate": sum(1 for r in rows if r["pattern_ok"]) / n,
            "solution_rate": (
                sum(1 for r in rows if r.get("solution_match")) / sum(1 for r in rows if r.get("solution_match") is not None)
                if any(r.get("solution_match") is not None for r in rows) else None
            ),
        }

    categories = {}
    for cat in sorted({r["category"] for r in results}):
        categories[cat] = _summary([r for r in results if r["category"] == cat])
    return {
        "suite_size": len(results),
        "reference": {"engine": "Stockfish", "depth": depth, "time_limit": time_limit},
        "summary": _summary(results),
        "categories": categories,
        "positions": results,
    }


def run_benchmark(
    model: ChessNet,
    device: torch.device,
    *,
    label: str,
    checkpoint_id: Optional[str] = None,
    run_id: Optional[str] = None,
    games_random: int = 20,
    games_greedy: int = 20,
    games_minimax2: int = 8,
    games_minimax4: int = 8,
    games_stockfish: int = 4,
    stockfish_depth: int = 2,
    tactical_depth: int = 8,
    max_plies: int = 200,
    seed: int = 1234,
    output_dir: Optional[str | Path] = None,
    include_holdout: bool = True,
) -> dict:
    started = time.time()
    counts = {
        "random": games_random,
        "greedy": games_greedy,
        "minimax_d2": games_minimax2,
        "minimax_d3": games_minimax4,
    }
    games = []
    eval_rows = []
    for idx, opponent in enumerate(ANCHOR_ORDER):
        n = int(counts.get(opponent, 0))
        if n <= 0:
            continue
        summary = evaluate_vs_opponent(
            model, opponent, n, seed + idx * 1000, device, max_plies=max_plies,
            openings=EVALUATION_OPENINGS,
        )
        if summary is None:
            continue
        row = {
            "opponent": opponent,
            "games": summary["games"],
            "wins": summary["wins"],
            "draws": summary["draws"],
            "losses": summary["losses"],
            "score": summary["score"],
            "win_rate": summary["wins"] / max(summary["games"], 1),
            "ci_low": summary["ci_low"],
            "ci_high": summary["ci_high"],
            "wilson_low": summary["wilson_low"],
            "wilson_high": summary["wilson_high"],
            "paired_ci_low": summary["paired_ci_low"],
            "paired_ci_high": summary["paired_ci_high"],
            "elo": summary["elo"],
            "elo_ci_low": summary["elo_ci_low"],
            "elo_ci_high": summary["elo_ci_high"],
            "elo_note": "relative to this anchor only; not absolute human Elo",
            "avg_plies": summary["avg_plies"],
            "by_color": summary["by_color"],
            "terminations": summary["terminations"],
            "ply_cap_rate": summary["ply_cap_rate"],
            "checkmate_rate": summary["checkmate_rate"],
        }
        games.append(row)
        eval_rows.append({
            "opponent": opponent,
            "score": summary["score"],
            "ci_low": summary["ci_low"],
        })
    if games_stockfish > 0:
        sf = benchmark_vs_stockfish(
            model, device, games=games_stockfish, depth=stockfish_depth, max_plies=min(max_plies or 100, 100),
        )
        games.append({
            k: sf[k] for k in (
                "opponent", "label", "games", "wins", "draws", "losses", "score", "win_rate",
                "by_color", "avg_plies", "depth",
            )
        })
    tactical = evaluate_tactics(model, device, depth=tactical_depth)
    holdout = None
    if include_holdout:
        from .tactics_holdout import TACTICAL_HOLDOUT, HOLDOUT_SOURCE
        holdout = evaluate_tactics(model, device, depth=tactical_depth, suite=TACTICAL_HOLDOUT)
        holdout["source"] = HOLDOUT_SOURCE
        holdout["note"] = "final holdout only; never used for training or selection"
    result = {
        "label": label,
        "run_id": run_id,
        "checkpoint_id": checkpoint_id,
        "created_at": time.time(),
        "duration_s": round(time.time() - started, 2),
        "settings": {
            "games_random": games_random, "games_greedy": games_greedy,
            "games_minimax2": games_minimax2, "games_minimax4": games_minimax4,
            "games_stockfish": games_stockfish, "stockfish_depth": stockfish_depth,
            "tactical_depth": tactical_depth, "max_plies": max_plies, "seed": seed,
            "openings": len(EVALUATION_OPENINGS),
            "openings_pairing": "same opening, colours swapped",
            "include_holdout": bool(include_holdout),
        },
        "anchors": games,
        "composite": composite_score(eval_rows),
        "composite_lb": composite_lower_bound(eval_rows),
        "tactical": tactical,
        "tactical_holdout": holdout,
    }
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in label)
        path = out / f"{safe}-{int(result['created_at'])}.json"
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
        result["path"] = str(path)
    return result


__all__ = [
    "TACTICAL_SUITE", "CATEGORY_LABELS", "benchmark_vs_stockfish", "evaluate_tactics",
    "run_benchmark",
]
