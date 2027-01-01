"""Neural-only puzzle evaluation with a fixed-depth Stockfish oracle.

The model never receives search or engine scores; Stockfish is used only as a
deterministic evaluation oracle for CP loss, mate misses and accepted
equivalent moves.  The final holdout is frozen and must only be consumed by
the designated final evaluation entry point.
"""

from __future__ import annotations

import dataclasses
import gzip
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Iterable, Optional

import chess
import numpy as np
import torch
import torch.nn.functional as F

from .encoding import ACTION_SIZE, encode_board, index_to_action, legal_mask
from .network import load_checkpoint


@dataclasses.dataclass(frozen=True)
class EngineScore:
    cp: Optional[int] = None
    mate: Optional[int] = None
    best_move: Optional[str] = None
    depth: Optional[int] = None

    def negate(self) -> "EngineScore":
        return EngineScore(
            cp=None if self.cp is None else -self.cp,
            mate=None if self.mate is None else -self.mate,
            best_move=self.best_move,
            depth=self.depth,
        )

    def scalar(self) -> float:
        if self.mate is not None:
            if self.mate > 0:
                return float(100000 - 100 * self.mate)
            return float(-100000 + 100 * (-self.mate))
        return float(self.cp if self.cp is not None else 0)


class StockfishOracle:
    """Persistent UCI Stockfish process fixed to one depth or node budget."""

    def __init__(self, path: str | Path = "/usr/games/stockfish", depth: int = 12,
                 nodes: Optional[int] = None, threads: int = 1, hash_mb: int = 32,
                 timeout: float = 30.0):
        self.path = str(path)
        self.depth = int(depth)
        self.nodes = int(nodes) if nodes is not None else None
        self.threads = int(threads)
        self.hash_mb = int(hash_mb)
        self.timeout = float(timeout)
        self._cache: dict[str, EngineScore] = {}
        self.process: Optional[subprocess.Popen] = None
        self._start()

    def _start(self) -> None:
        self.process = subprocess.Popen(
            [self.path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1,
        )
        self._send("uci")
        self._read_until("uciok")
        self._send(f"setoption name Threads value {self.threads}")
        self._send(f"setoption name Hash value {self.hash_mb}")
        self._send("setoption name MultiPV value 1")
        self._send("isready")
        self._read_until("readyok")

    def _send(self, command: str) -> None:
        assert self.process is not None and self.process.stdin is not None
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()

    def _read_until(self, marker: str) -> list[str]:
        assert self.process is not None and self.process.stdout is not None
        lines: list[str] = []
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError(f"Stockfish exited while waiting for {marker!r}")
            line = line.strip()
            lines.append(line)
            if line.startswith(marker):
                return lines

    def close(self) -> None:
        if self.process is None:
            return
        try:
            self._send("quit")
        except Exception:
            pass
        try:
            self.process.wait(timeout=5)
        except Exception:
            self.process.kill()
        self.process = None

    def __enter__(self) -> "StockfishOracle":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def evaluate(self, fen: str) -> EngineScore:
        cached = self._cache.get(fen)
        if cached is not None:
            return cached
        if self.process is None:
            self._start()
        self._send("position fen " + fen)
        if self.nodes is not None:
            self._send(f"go nodes {self.nodes}")
        else:
            self._send(f"go depth {self.depth}")
        cp: Optional[int] = None
        mate: Optional[int] = None
        best_move: Optional[str] = None
        depth_seen: Optional[int] = None
        while True:
            assert self.process is not None and self.process.stdout is not None
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError("Stockfish exited during search")
            line = line.strip()
            if line.startswith("info "):
                parts = line.split()
                for i, token in enumerate(parts):
                    if token == "depth" and i + 1 < len(parts):
                        try:
                            depth_seen = int(parts[i + 1])
                        except ValueError:
                            pass
                    if token == "score" and i + 2 < len(parts):
                        kind = parts[i + 1]
                        try:
                            val = int(parts[i + 2])
                        except ValueError:
                            continue
                        if kind == "cp":
                            cp, mate = val, None
                        elif kind == "mate":
                            cp, mate = None, val
            elif line.startswith("bestmove"):
                tokens = line.split()
                best_move = tokens[1] if len(tokens) > 1 else None
                break
        score = EngineScore(cp=cp, mate=mate, best_move=best_move, depth=depth_seen)
        self._cache[fen] = score
        return score


def load_puzzle_positions(path: str | Path) -> tuple[list[dict], dict]:
    """Load final_holdout.json or JSONL(.gz) dev/train pools."""
    p = Path(path)
    if not p.is_absolute():
        p = Path(__file__).resolve().parents[2] / p
    if p.suffix == ".json":
        payload = json.loads(p.read_text())
        positions = list(payload.get("positions") or [])
        meta = {k: v for k, v in payload.items() if k != "positions"}
        return positions, meta
    opener = gzip.open if p.suffix == ".gz" else open
    positions = []
    with opener(p, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                positions.append(json.loads(line))
    return positions, {"source": str(p)}


def _model_topk(model: torch.nn.Module, device: torch.device, board: chess.Board, k: int = 3):
    legal = list(board.legal_moves)
    state = torch.from_numpy(encode_board(board)).unsqueeze(0).to(device)
    mask = torch.from_numpy(legal_mask(legal)).unsqueeze(0).to(device)
    model.eval()
    with torch.inference_mode():
        logits, _ = model(state)
        masked = logits.masked_fill(~mask, -1e9)
        logp = F.log_softmax(masked, dim=-1)
        values, indices = torch.topk(logp, k=min(k, len(legal)), dim=-1)
    out = []
    for val, idx in zip(values[0].tolist(), indices[0].tolist()):
        move = index_to_action(int(idx))
        if move not in legal:
            raise RuntimeError(f"model selected illegal move {move.uci()} for {board.fen()}")
        out.append({"move": move, "uci": move.uci(), "logp": float(val)})
    return out


def evaluate_after_move(oracle: StockfishOracle, board: chess.Board, move: chess.Move) -> EngineScore:
    """Oracle score after ``move`` from the mover's perspective."""
    if not board.is_legal(move):
        raise ValueError(f"illegal move {move.uci()} in {board.fen()}")
    after = board.copy(stack=False)
    after.push(move)
    if after.is_checkmate():
        return EngineScore(cp=None, mate=1, best_move=move.uci(), depth=oracle.depth)
    if after.is_game_over(claim_draw=True):
        return EngineScore(cp=0, mate=None, best_move=move.uci(), depth=oracle.depth)
    return oracle.evaluate(after.fen()).negate()


def assess_move(
    oracle: StockfishOracle,
    board: chess.Board,
    move: chess.Move,
    expected_uci: str,
    *,
    best_score: Optional[EngineScore] = None,
    alt_cp: int = 50,
    miss_threshold_cp: int = 200,
) -> dict:
    """Evaluate one deterministic model move against the oracle."""
    if not board.is_legal(move):
        return {"legal": False, "accepted": False, "blunder": False, "mate_miss": False,
                "cp_loss": None, "candidate_score": None}
    if best_score is None:
        best_score = oracle.evaluate(board.fen())
    cand = evaluate_after_move(oracle, board, move)
    # A checkmate after the move is always a solved move, regardless of depth.
    after = board.copy(stack=False)
    after.push(move)
    if after.is_checkmate():
        cand = EngineScore(cp=None, mate=1, best_move=move.uci(), depth=cand.depth)
    best_mate = best_score.mate
    cand_mate = cand.mate
    mate_case = best_mate is not None and best_mate > 0
    mate_miss = bool(mate_case and not (cand_mate is not None and cand_mate > 0))
    cp_loss: Optional[float] = None
    blunder = False
    if mate_case:
        cp_loss = 0.0 if not mate_miss else None
    else:
        if cand_mate is not None and cand_mate < 0 and (best_mate is None or best_mate >= 0):
            cp_loss = 10000.0
            blunder = True
        elif cand_mate is not None and cand_mate > 0:
            cp_loss = 0.0
        else:
            best_val = best_score.cp if best_score.cp is not None else 0
            cand_val = cand.cp if cand.cp is not None else 0
            cp_loss = float(max(0, int(best_val) - int(cand_val)))
            blunder = cp_loss > float(miss_threshold_cp)
    accepted = False
    if move.uci() == expected_uci:
        accepted = True
    elif after.is_checkmate():
        accepted = True
    elif mate_case:
        accepted = not mate_miss
    else:
        accepted = cp_loss is not None and cp_loss <= float(alt_cp)
    return {
        "legal": True,
        "accepted": bool(accepted),
        "blunder": bool(blunder),
        "mate_miss": bool(mate_miss),
        "cp_loss": cp_loss,
        "candidate_score": dataclasses.asdict(cand),
        "best_score": dataclasses.asdict(best_score),
        "exact": bool(move.uci() == expected_uci),
        "checkmate": bool(after.is_checkmate()),
    }


def _bucket_metrics(records: list[dict], key: str) -> dict:
    buckets: dict[str, dict] = {}
    for rec in records:
        bucket = str(rec.get(key, "unknown"))
        entry = buckets.setdefault(bucket, {
            "n": 0, "top1_accepted": 0, "top3_accepted": 0,
            "solution_accepted": 0, "solution_exact": 0,
            "blunder": 0, "mate_cases": 0, "mate_misses": 0,
            "illegal_moves": 0, "cp_losses": [],
        })
        entry["n"] += 1
        entry["top1_accepted"] += int(rec["top1_accepted"])
        entry["top3_accepted"] += int(rec["top3_accepted"])
        entry["solution_accepted"] += int(rec["solution_accepted"])
        entry["solution_exact"] += int(rec["solution_exact"])
        entry["blunder"] += int(rec["blunder"])
        entry["mate_cases"] += int(rec["mate_case"])
        entry["mate_misses"] += int(rec["mate_miss"])
        entry["illegal_moves"] += int(rec["illegal_moves"])
        if rec.get("cp_loss") is not None:
            entry["cp_losses"].append(float(rec["cp_loss"]))
    out = {}
    for bucket, entry in sorted(buckets.items()):
        losses = entry.pop("cp_losses")
        n = max(entry["n"], 1)
        non_mate_n = max(entry["n"] - entry["mate_cases"], 1)
        entry["top1_rate"] = entry["top1_accepted"] / n
        entry["top3_rate"] = entry["top3_accepted"] / n
        entry["solution_accepted_rate"] = entry["solution_accepted"] / n
        entry["solution_exact_rate"] = entry["solution_exact"] / n
        entry["blunder_rate_noncases"] = entry["blunder"] / non_mate_n
        entry["mate_miss_rate"] = entry["mate_misses"] / max(entry["mate_cases"], 1)
        entry["cp_loss_median"] = float(np.median(losses)) if losses else None
        entry["cp_loss_mean"] = float(np.mean(losses)) if losses else None
        out[bucket] = entry
    return out


def summarize_puzzle_records(records: list[dict], seed: int = 20270101) -> dict:
    n = len(records)
    if n == 0:
        return {"count": 0}
    top1 = np.array([r["top1_accepted"] for r in records], dtype=float)
    top3 = np.array([r["top3_accepted"] for r in records], dtype=float)
    sol = np.array([r["solution_accepted"] for r in records], dtype=float)
    sol_exact = np.array([r["solution_exact"] for r in records], dtype=float)
    blunder = np.array([r["blunder"] for r in records], dtype=float)
    mate_cases = np.array([r["mate_case"] for r in records], dtype=bool)
    mate_miss = np.array([r["mate_miss"] for r in records], dtype=float)
    cp_losses = [float(r["cp_loss"]) for r in records if r.get("cp_loss") is not None]
    non_mate_idx = ~mate_cases
    blunder_rate = float(blunder[non_mate_idx].mean()) if non_mate_idx.any() else 0.0
    illegal = int(sum(int(r["illegal_moves"]) for r in records))
    return {
        "count": int(n),
        "top1_accepted": int(top1.sum()),
        "top1_rate": float(top1.mean()),
        "top3_accepted": int(top3.sum()),
        "top3_rate": float(top3.mean()),
        "solution_accepted": int(sol.sum()),
        "solution_accepted_rate": float(sol.mean()),
        "solution_exact": int(sol_exact.sum()),
        "solution_exact_rate": float(sol_exact.mean()),
        "blunder": int(blunder.sum()),
        "blunder_rate": blunder_rate,
        "non_mate_count": int(non_mate_idx.sum()),
        "mate_cases": int(mate_cases.sum()),
        "mate_misses": int(mate_miss.sum()),
        "mate_miss_rate": float(mate_miss.sum() / max(int(mate_cases.sum()), 1)),
        "cp_loss_median": float(np.median(cp_losses)) if cp_losses else None,
        "cp_loss_mean": float(np.mean(cp_losses)) if cp_losses else None,
        "illegal_moves": illegal,
        "buckets": {
            "motif": _bucket_metrics(records, "motif"),
            "difficulty": _bucket_metrics(records, "difficulty"),
            "phase": _bucket_metrics(records, "phase"),
            "colour": _bucket_metrics(records, "colour"),
        },
        "per_puzzle": records,
    }


def evaluate_checkpoint_on_puzzles(
    checkpoint_path: str | Path,
    positions: list[dict],
    oracle: Optional[StockfishOracle],
    *,
    device: str = "cpu",
    alt_cp: int = 50,
    miss_threshold_cp: int = 200,
    limit: Optional[int] = None,
    progress: Optional[callable] = None,
) -> dict:
    torch_device = torch.device(device)
    model, extra = load_checkpoint(checkpoint_path, torch_device)
    selected = positions[:limit] if limit else positions
    records: list[dict] = []
    started = time.time()
    for idx, pos in enumerate(selected):
        fen = pos.get("fen_after_setup")
        user_moves = pos.get("user_moves") or []
        opponent_replies = pos.get("opponent_replies") or []
        if not fen or not user_moves:
            continue
        board = chess.Board(fen)
        top = _model_topk(model, torch_device, board, k=3)
        top1 = top[0]
        if oracle is not None:
            best_score = oracle.evaluate(board.fen())
            first_assess = assess_move(
                oracle, board, top1["move"], user_moves[0], best_score=best_score,
                alt_cp=alt_cp, miss_threshold_cp=miss_threshold_cp,
            )
            top3_assess = [
                assess_move(
                    oracle, board, item["move"], user_moves[0], best_score=best_score,
                    alt_cp=alt_cp, miss_threshold_cp=miss_threshold_cp,
                ) for item in top
            ]
            # Whole solution: assess top1 at every user turn of the published
            # line; alternatives accepted by the oracle are equal moves.
            line_board = board.copy(stack=False)
            solution_accepted = True
            solution_exact = True
            for move_idx, expected_uci in enumerate(user_moves):
                line_top = _model_topk(model, torch_device, line_board, k=1)[0]
                if move_idx == 0:
                    assess = first_assess
                else:
                    assess = assess_move(
                        oracle, line_board, line_top["move"], expected_uci,
                        alt_cp=alt_cp, miss_threshold_cp=miss_threshold_cp,
                    )
                solution_accepted = solution_accepted and bool(assess["accepted"])
                solution_exact = solution_exact and bool(assess["exact"] or assess["checkmate"])
                expected_move = chess.Move.from_uci(expected_uci)
                if not line_board.is_legal(expected_move):
                    solution_accepted = False
                    solution_exact = False
                    break
                line_board.push(expected_move)
                if move_idx < len(opponent_replies):
                    try:
                        reply = chess.Move.from_uci(opponent_replies[move_idx])
                    except Exception:
                        break
                    if line_board.is_legal(reply):
                        line_board.push(reply)
        else:
            first_assess = {
                "accepted": top1["uci"] == user_moves[0],
                "exact": top1["uci"] == user_moves[0],
                "checkmate": False,
                "blunder": False,
                "mate_miss": False,
                "cp_loss": None,
            }
            top3_assess = [
                {"accepted": item["uci"] == user_moves[0]} for item in top
            ]
            line_board = board.copy(stack=False)
            solution_exact = True
            for move_idx, expected_uci in enumerate(user_moves):
                line_top = _model_topk(model, torch_device, line_board, k=1)[0]
                if line_top["uci"] != expected_uci:
                    solution_exact = False
                    break
                expected_move = chess.Move.from_uci(expected_uci)
                if not line_board.is_legal(expected_move):
                    solution_exact = False
                    break
                line_board.push(expected_move)
                if move_idx < len(opponent_replies):
                    try:
                        reply = chess.Move.from_uci(opponent_replies[move_idx])
                    except Exception:
                        break
                    if line_board.is_legal(reply):
                        line_board.push(reply)
            solution_accepted = solution_exact
        mate_case = bool(
            oracle is not None and first_assess["best_score"]["mate"] is not None
            and first_assess["best_score"]["mate"] > 0
        )
        illegal_moves = 0
        for item in top:
            if item["move"] not in board.legal_moves:
                illegal_moves += 1
        rec = {
            "puzzle_id": pos.get("puzzle_id"),
            "group_hash": pos.get("group_hash"),
            "motif": pos.get("motif", "unknown"),
            "difficulty": pos.get("difficulty", "unknown"),
            "phase": pos.get("phase", "unknown"),
            "colour": pos.get("colour", "unknown"),
            "top1_move": top1["uci"],
            "top1_exact": bool(first_assess.get("exact")),
            "top1_accepted": bool(first_assess["accepted"]),
            "top3_uci": [item["uci"] for item in top],
            "top3_accepted": bool(any(a["accepted"] for a in top3_assess)),
            "solution_accepted": bool(solution_accepted),
            "solution_exact": bool(solution_exact),
            "blunder": bool(first_assess.get("blunder", False)),
            "mate_case": mate_case,
            "mate_miss": bool(first_assess.get("mate_miss", False)),
            "cp_loss": first_assess.get("cp_loss"),
            "illegal_moves": illegal_moves,
            "first_assess": first_assess if oracle is not None else None,
        }
        records.append(rec)
        if progress is not None and (idx + 1) % max(1, progress) == 0:
            print(f"  evaluated {idx + 1}/{len(selected)}", flush=True)
    summary = summarize_puzzle_records(records)
    summary["checkpoint"] = str(checkpoint_path)
    summary["checkpoint_extra"] = extra
    summary["elapsed_seconds"] = round(time.time() - started, 3)
    summary["oracle"] = ({
        "kind": "stockfish", "depth": oracle.depth, "nodes": oracle.nodes,
        "alt_cp": alt_cp, "blunder_cp": miss_threshold_cp,
    } if oracle is not None else {"kind": "none", "alt_cp": alt_cp, "blunder_cp": miss_threshold_cp})
    return summary


def paired_bootstrap_diff(
    values_a: Iterable[float], values_b: Iterable[float], *,
    seed: int, resamples: int = 4000, statistic: str = "mean",
) -> dict:
    a = np.asarray(list(values_a), dtype=float)
    b = np.asarray(list(values_b), dtype=float)
    if len(a) != len(b) or len(a) == 0:
        return {"diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0}
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(resamples, len(diff)))
    samples = diff[idx]
    if statistic == "median":
        point = float(np.median(diff))
        boots = np.median(samples, axis=1)
    else:
        point = float(np.mean(diff))
        boots = samples.mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff": point, "ci_low": float(lo), "ci_high": float(hi), "n": int(len(diff))}


def paired_comparison(result_a: dict, result_b: dict, *,
                      seed: int = 20270101, resamples: int = 4000) -> dict:
    """Paired comparison of result_a minus result_b on identical puzzles."""
    a = result_a.get("per_puzzle") or []
    b = result_b.get("per_puzzle") or []
    if len(a) != len(b) or [r["puzzle_id"] for r in a] != [r["puzzle_id"] for r in b]:
        raise ValueError("paired comparison requires identical puzzle order")
    out = {}
    for key in ("top1_accepted", "top3_accepted", "solution_accepted", "solution_exact",
                "blunder", "mate_miss"):
        vals_a = [float(r[key]) for r in a]
        vals_b = [float(r[key]) for r in b]
        out[key] = paired_bootstrap_diff(vals_a, vals_b, seed=seed, resamples=resamples)
    cp_pairs = [
        (float(r["cp_loss"]), float(q["cp_loss"]))
        for r, q in zip(a, b)
        if r.get("cp_loss") is not None and q.get("cp_loss") is not None
    ]
    if cp_pairs:
        out["cp_loss_mean"] = paired_bootstrap_diff(
            [p[0] for p in cp_pairs], [p[1] for p in cp_pairs],
            seed=seed, resamples=resamples, statistic="mean",
        )
        out["cp_loss_median"] = paired_bootstrap_diff(
            [p[0] for p in cp_pairs], [p[1] for p in cp_pairs],
            seed=seed, resamples=resamples, statistic="median",
        )
    return out


__all__ = [
    "EngineScore", "StockfishOracle", "load_puzzle_positions",
    "evaluate_after_move", "assess_move", "summarize_puzzle_records",
    "evaluate_checkpoint_on_puzzles", "paired_bootstrap_diff", "paired_comparison",
]
