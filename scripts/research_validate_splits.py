#!/usr/bin/env python3
"""Validate generated Lichess splits, holdout artifacts and curriculum pools."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

import chess

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tinychess.chess8.tactical_curriculum import load_curriculum, load_puzzle_pool  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def validate_position(rec: dict) -> None:
    board = chess.Board(rec["fen_original"])
    setup = chess.Move.from_uci(rec["setup_move"])
    if not board.is_legal(setup):
        raise ValueError(f"{rec['puzzle_id']}: illegal setup move {rec['setup_move']}")
    board.push(setup)
    if " ".join(board.fen().split()[:4]) != " ".join(rec["fen_after_setup"].split()[:4]):
        raise ValueError(f"{rec['puzzle_id']}: fen_after_setup mismatch")
    moves = rec["moves"]
    full = chess.Board(rec["fen_original"])
    for uci in moves:
        mv = chess.Move.from_uci(uci)
        if not full.is_legal(mv):
            raise ValueError(f"{rec['puzzle_id']}: illegal solution move {uci}")
        full.push(mv)
    if rec["user_moves"] != moves[1::2]:
        raise ValueError(f"{rec['puzzle_id']}: user_moves mismatch")
    if rec["opponent_replies"] != moves[2::2]:
        raise ValueError(f"{rec['puzzle_id']}: opponent_replies mismatch")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir", type=Path, default=Path("data/research/followup-20270101"),
    )
    args = parser.parse_args(argv)
    root = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    meta = json.loads((root / "metadata.json").read_text())
    errors: list[str] = []
    for name, info in meta["files"].items():
        path = root / info["path"]
        if not path.exists():
            errors.append(f"missing {name}: {path}")
        elif _sha256(path) != info["sha256"]:
            errors.append(f"sha256 mismatch for {name}")
    final_path = root / meta["files"]["final_holdout"]["path"]
    final = json.loads(final_path.read_text())
    if not final.get("frozen"):
        errors.append("final holdout is not frozen")
    final_sha = _sha256(final_path)
    sha_file = final_path.with_name(final_path.name + ".sha256").read_text().strip()
    if sha_file.split()[0] != final_sha:
        errors.append("final_holdout.sha256 does not match")

    def load_jsonl(path: Path) -> list[dict]:
        opener = gzip.open if path.suffix == ".gz" else open
        out = []
        with opener(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    out.append(json.loads(line))
        return out

    manifest_path = root / meta["files"]["split_manifest"]["path"]
    manifest = load_jsonl(manifest_path)
    if len(manifest) != meta["filtered_pool"]:
        errors.append("manifest row count != filtered_pool")
    manifest_by_id = {r["puzzle_id"]: r for r in manifest}
    if len(manifest_by_id) != len(manifest):
        errors.append("duplicate puzzle_id in manifest")
    split_counts = Counter(r["split"] for r in manifest)
    if dict(split_counts) != meta["split_counts"]:
        errors.append(f"split counts mismatch: {dict(split_counts)} vs {meta['split_counts']}")

    final_positions = final["positions"]
    if len(final_positions) != meta["selected_counts"]["final_holdout"]:
        errors.append("final count mismatch")
    dev_positions = load_puzzle_pool(root / meta["files"]["dev_pool"]["path"])
    train_positions = load_puzzle_pool(root / meta["files"]["train_curriculum_pool"]["path"])
    if len(dev_positions) != meta["selected_counts"]["dev_pool"]:
        errors.append("dev count mismatch")
    if len(train_positions) != meta["selected_counts"]["train_curriculum_pool"]:
        errors.append("train count mismatch")

    selected_by_split = {
        "final": final_positions,
        "dev": dev_positions,
        "train": train_positions,
    }
    groups: dict[str, set[str]] = {}
    for split, records in selected_by_split.items():
        groups[split] = set()
        for rec in records:
            try:
                validate_position(rec)
            except Exception as exc:
                errors.append(str(exc))
            man = manifest_by_id.get(rec["puzzle_id"])
            if man is None:
                errors.append(f"{rec['puzzle_id']} missing from manifest")
            else:
                if man["split"] != split:
                    errors.append(f"{rec['puzzle_id']} manifest split {man['split']} != {split}")
                if man["group_hash"] != rec.get("group_hash"):
                    errors.append(f"{rec['puzzle_id']} group hash mismatch")
            groups[split].add(rec["group_hash"])
    for a, b in (("final", "dev"), ("final", "train"), ("dev", "train")):
        overlap = groups[a] & groups[b]
        if overlap:
            errors.append(f"group overlap {a}/{b}: {len(overlap)}")

    curriculum = load_curriculum(
        root / meta["files"]["train_curriculum_pool"]["path"],
        root / meta["files"]["dev_pool"]["path"],
    )
    stage_counts = {k: len(v) for k, v in curriculum.stage_pools.items()}
    motif_counts = dict(Counter(r.get("motif", "unknown") for r in train_positions))
    summary = {
        "ok": not errors,
        "errors": errors,
        "filtered_pool": meta["filtered_pool"],
        "split_counts": meta["split_counts"],
        "selected_counts": meta["selected_counts"],
        "final_count": len(final_positions),
        "final_motifs": dict(Counter(r["motif"] for r in final_positions)),
        "final_difficulty": dict(Counter(r["difficulty"] for r in final_positions)),
        "final_phase": dict(Counter(r["phase"] for r in final_positions)),
        "final_colour": dict(Counter(r["colour"] for r in final_positions)),
        "train_motifs": motif_counts,
        "curriculum_stage_counts": stage_counts,
        "dev_puzzles": len(curriculum.dev_puzzles),
        "final_sha256": final_sha,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
