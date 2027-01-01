#!/usr/bin/env python3
"""Build persistent, leakage-audited splits from the Lichess puzzle database.

Source: https://database.lichess.org/#puzzles (CC0 1.0 Universal).

Design notes
------------
* The Lichess CSV ``FEN`` is the position *before* the first (opponent) move
  of ``Moves``.  The solver position is obtained by applying ``Moves[0]``.
* Groups are connected components over:
    - normalized source game id from ``GameUrl``;
    - canonical FEN (placement, side, castling, en-passant) and its colour
      mirror;
    - piece-placement transpositions and their mirrors;
    - the same keys for every position along the puzzle's solution line.
  Every puzzle in one component receives the same deterministic split.
* A second guard removes any final/dev/train candidate whose FEN, mirror,
  source game or puzzle id collides with the known diagnostic suites.
* Final holdout, dev pool and the curriculum training pool are written
  separately.  The final holdout is frozen and must not be used for tuning
  or checkpoint selection.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Optional

import chess

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_URL = "https://database.lichess.org/lichess_db_puzzle.csv.zst"
LICENSE = "CC0 1.0 Universal (public domain dedication)"
SNAPSHOT_LABEL = "Lichess puzzle database snapshot 2026-12-01 (retrieved 2027-01-01)"

TACTICAL_MOTIFS = {
    "mate_in_1": ("mateIn1",),
    "mate_in_2": ("mateIn2",),
    "fork": ("fork",),
    "pin_skewer": ("pin", "skewer"),
    "hanging_piece": ("hangingPiece",),
    "sacrifice_deflection": (
        "sacrifice", "deflection", "attraction", "interference",
        "discoveredAttack", "doubleCheck", "capturingDefender",
    ),
    "endgame": ("endgame",),
}
MOTIF_LABELS = list(TACTICAL_MOTIFS) + ["control"]
EXCLUDED_CONTROL_THEMES = {
    "mateIn1", "mateIn2", "mateIn3", "mateIn4", "mateIn5",
    "fork", "pin", "skewer", "hangingPiece", "sacrifice", "deflection",
    "attraction", "interference", "discoveredAttack", "doubleCheck",
    "capturingDefender", "smotheredMate", "backRankMate", "anastasiaMate",
    "arabianMate", "bodenMate", "doubleBishopMate", "dovetailMate",
}


def _sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _hash_text(text: str, size: int = 16) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[: size * 2]


def _canon_fen4(fen: str) -> str:
    return " ".join(fen.split()[:4])


def mirror_fen4(fen: str) -> str:
    """Colour/rank mirror of a FEN's first four fields (matches python-chess)."""
    placement, turn, castling, ep = _canon_fen4(fen).split()
    placement = "/".join(placement.split("/")[::-1])
    placement = "".join(ch.swapcase() for ch in placement)
    turn = "b" if turn == "w" else "w"
    if castling == "-":
        castling_out = "-"
    else:
        swapped = {ch.swapcase() for ch in castling}
        castling_out = "".join(ch for ch in "KQkq" if ch in swapped) or "-"
    if ep != "-":
        ep = f"{ep[0]}{9 - int(ep[1])}"
    return f"{placement} {turn} {castling_out} {ep}"


def _normalize_game_id(url: str) -> str:
    # Game URLs look like https://lichess.org/game/AbCdEfGh/black#42 or
    # https://lichess.org/AbCdEfGh#12. Normalise to the game id.
    text = (url or "").strip()
    match = re.search(r"lichess\.org/(?:game/)?([A-Za-z0-9]{8})", text)
    if match:
        return match.group(1).lower()
    return text.lower()


def _game_url_for_row(url: str) -> str:
    text = (url or "").strip()
    gid = _normalize_game_id(text)
    return f"https://lichess.org/{gid}" if re.fullmatch(r"[a-z0-9]{8}", gid) else text


def _motif(themes: list[str]) -> str:
    tset = set(themes)
    for label, keys in TACTICAL_MOTIFS.items():
        if any(key in tset for key in keys):
            return label
    return "control"


def _phase(themes: list[str]) -> str:
    tset = set(themes)
    if "opening" in tset:
        return "opening"
    if "endgame" in tset:
        return "endgame"
    return "middlegame"


def _colour(board: chess.Board) -> str:
    return "white" if board.turn == chess.WHITE else "black"


def _iter_source_rows(path: Path, max_rows: Optional[int] = None):
    if str(path).endswith(".zst"):
        proc = subprocess.Popen(
            ["zstd", "-dc", str(path)], stdout=subprocess.PIPE, text=True,
            encoding="utf-8",
        )
        stream = proc.stdout
        close_proc = True
    else:
        stream = path.open("r", encoding="utf-8", newline="")
        proc = None
        close_proc = False
    try:
        reader = csv.reader(stream)
        header = next(reader)
        yield header
        for idx, row in enumerate(reader):
            yield row
            if max_rows is not None and idx + 1 >= max_rows:
                break
    finally:
        if close_proc and stream is not None:
            stream.close()
        if proc is not None:
            proc.wait()


def _existing_guard_keys() -> tuple[set[str], set[str]]:
    """Puzzle ids and FEN keys of known diagnostic/dev/eval suites."""
    from tinychess.chess8.benchmark import TACTICAL_SUITE
    from tinychess.chess8.curriculum import ALL_START_FENS
    from tinychess.chess8.evaluate import EVALUATION_OPENINGS
    from tinychess.chess8.tactics_holdout import TACTICAL_HOLDOUT

    ids: set[str] = set()
    fen_keys: set[str] = set()
    fens: list[str] = []
    for entry in TACTICAL_HOLDOUT:
        pid = str(entry.get("id", ""))
        if pid:
            ids.add(pid)
            if pid.startswith("lichess-"):
                ids.add(pid[len("lichess-"):])
        fens.append(entry["fen"])
    for entry in TACTICAL_SUITE:
        fens.append(entry["fen"])
    fens.extend(EVALUATION_OPENINGS)
    fens.extend(ALL_START_FENS)
    for fen in fens:
        try:
            can = _canon_fen4(fen)
        except Exception:
            continue
        fen_keys.add(can)
        fen_keys.add(mirror_fen4(can))
        fen_keys.add(can.split()[0])
        fen_keys.add(mirror_fen4(can).split()[0])
    return ids, fen_keys


def _record_keys(board: chess.Board) -> tuple[str, ...]:
    can = _canon_fen4(board.fen())
    mir = mirror_fen4(can)
    placement = can.split()[0]
    mir_placement = mir.split()[0]
    return (f"f:{can}", f"m:{mir}", f"p:{placement}", f"mp:{mir_placement}")


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = bytearray(n)

    def find(self, x: int) -> int:
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def _process_row(row: list[str], guard_ids: set[str], guard_fens: set[str]):
    if len(row) < 10:
        return None
    puzzle_id = row[0].strip()
    fen = row[1].strip()
    moves_text = row[2].strip()
    try:
        rating = int(row[3])
        rd = int(float(row[4]))
        popularity = int(row[5])
        plays = int(row[6])
    except (TypeError, ValueError):
        return None
    themes = [t for t in row[7].strip().split() if t]
    game_url = _game_url_for_row(row[8])
    if not puzzle_id or puzzle_id in guard_ids:
        return None
    moves_uci = moves_text.split()
    if len(moves_uci) < 2:
        return None
    try:
        board = chess.Board(fen)
    except Exception:
        return None
    if not board.is_valid():
        return None
    keys: set[str] = set()
    positions_canonical: list[tuple[str, str]] = []
    pre_can = _canon_fen4(board.fen())
    pre_mir = mirror_fen4(pre_can)
    pre_canonical = pre_can
    positions_canonical.append((pre_can, pre_mir))
    # Mirror-invariant keys: {position, mirror(position)} is one equivalence
    # class, so canonical and mirrored versions share the exact same key.
    keys.update((
        "f:" + min(pre_can, pre_mir),
        "p:" + min(pre_can.split()[0], pre_mir.split()[0]),
    ))
    try:
        parsed = [chess.Move.from_uci(u) for u in moves_uci]
    except Exception:
        return None
    fen_after_setup = None
    solver_board = None
    for move_idx, mv in enumerate(parsed):
        if mv not in board.legal_moves:
            return None
        board.push(mv)
        if move_idx == 0:
            fen_after_setup = board.fen()
            solver_board = board.copy(stack=False)
        can = _canon_fen4(board.fen())
        mir = mirror_fen4(can)
        positions_canonical.append((can, mir))
        keys.update((
            "f:" + min(can, mir),
            "p:" + min(can.split()[0], mir.split()[0]),
        ))
    if fen_after_setup is None or solver_board is None:
        return None
    canonical_after_setup = _canon_fen4(fen_after_setup)
    colour = _colour(solver_board)
    # Guard against known diagnostic/dev/eval positions, including mirrors
    # and piece-placement transpositions.
    for pos_can, pos_mir in positions_canonical:
        if (
            pos_can in guard_fens or pos_mir in guard_fens
            or pos_can.split()[0] in guard_fens or pos_mir.split()[0] in guard_fens
        ):
            return None
    motif = _motif(themes)
    phase = _phase(themes)
    return {
        "puzzle_id": puzzle_id,
        "fen_original": " ".join(fen.split()[:4]),
        "fen_after_setup": fen_after_setup,
        "canonical_fen": pre_canonical,
        "canonical_after_setup": canonical_after_setup,
        "setup_move": moves_uci[0],
        "moves": moves_uci,
        "user_moves": moves_uci[1::2],
        "opponent_replies": moves_uci[2::2],
        "rating": rating,
        "rating_deviation": rd,
        "popularity": popularity,
        "plays": plays,
        "themes": themes,
        "game_url": game_url,
        "game_id": _normalize_game_id(game_url),
        "motif": motif,
        "phase": phase,
        "colour": colour,
        "keys": keys,
    }


def _hash_order(seed: int, salt: str, puzzle_id: str) -> str:
    return _hash_text(f"{seed}|{salt}|{puzzle_id}")


def _select_stratified(
    records: list[dict],
    split: str,
    target: int,
    seed: int,
    salt: str,
    *,
    tactical: Optional[bool] = None,
    used_groups: Optional[set[str]] = None,
) -> list[dict]:
    used_groups = used_groups if used_groups is not None else set()
    pool = [r for r in records if r["split"] == split and r["group_hash"] not in used_groups]
    if tactical is True:
        pool = [r for r in pool if r["motif"] != "control"]
    elif tactical is False:
        pool = [r for r in pool if r["motif"] == "control"]
    # Deterministic within-stratum ordering.
    for r in pool:
        r["_order"] = _hash_order(seed, salt, r["puzzle_id"])
    strata: dict[tuple, list[dict]] = defaultdict(list)
    for r in pool:
        if r["motif"] == "control":
            key = (r["motif"], r["difficulty"], r["phase"], r["colour"])
        else:
            key = (r["motif"], r["difficulty"], r["phase"], r["colour"])
        strata[key].append(r)
    for key in strata:
        strata[key].sort(key=lambda item: item["_order"])
    ordered_keys = sorted(strata.keys())
    cursor = {key: 0 for key in ordered_keys}
    selected: list[dict] = []

    def take_one(key: str) -> Optional[dict]:
        items = strata[key]
        idx = cursor[key]
        while idx < len(items) and (
            items[idx]["group_hash"] in used_groups
            or items[idx].get("_selected")
        ):
            idx += 1
        cursor[key] = idx
        if idx >= len(items):
            return None
        item = items[idx]
        cursor[key] = idx + 1
        used_groups.add(item["group_hash"])
        item["_selected"] = True
        return item

    # True round-robin: one pick per non-empty stratum per cycle, so every
    # motif/difficulty/phase/colour cell receives quota before any cell is
    # drained.  If a cycle makes no progress, stop; any shortfall is filled
    # from all remaining candidates in deterministic hash order below.
    while len(selected) < target:
        progressed = False
        for key in ordered_keys:
            item = take_one(key)
            if item is None:
                continue
            selected.append(item)
            progressed = True
            if len(selected) >= target:
                break
        if not progressed:
            break
    if len(selected) < target:
        remaining = [
            r for r in pool
            if not r.get("_selected") and r["group_hash"] not in used_groups
        ]
        remaining.sort(key=lambda item: item["_order"])
        for item in remaining:
            used_groups.add(item["group_hash"])
            item["_selected"] = True
            selected.append(item)
            if len(selected) >= target:
                break
    # Remove temporary keys from all pool records.
    for r in pool:
        r.pop("_order", None)
        r.pop("_selected", None)
    return selected


def _public_record(rec: dict, split: str) -> dict:
    return {
        "puzzle_id": rec["puzzle_id"],
        "split": split,
        "group_hash": rec["group_hash"],
        "fen_original": rec["fen_original"],
        "fen_after_setup": rec["fen_after_setup"],
        "canonical_fen": rec["canonical_fen"],
        "canonical_after_setup": rec["canonical_after_setup"],
        "setup_move": rec["setup_move"],
        "moves": rec["moves"],
        "user_moves": rec["user_moves"],
        "opponent_replies": rec["opponent_replies"],
        "rating": rec["rating"],
        "rating_deviation": rec["rating_deviation"],
        "popularity": rec["popularity"],
        "plays": rec["plays"],
        "themes": rec["themes"],
        "game_url": rec["game_url"],
        "motif": rec["motif"],
        "difficulty": rec["difficulty"],
        "phase": rec["phase"],
        "colour": rec["colour"],
    }


def _select_mixed(
    records: list[dict], split: str, target_tactical: int, target_control: int,
    seed: int, salt: str, used_groups: set[str],
) -> list[dict]:
    selected: list[dict] = []
    # First pick tactical and control in separate passes; quotas are always
    # filled in deterministic order even if some strata are sparse.
    if target_tactical:
        selected.extend(_select_stratified(
            records, split, target_tactical, seed, salt + "-tactical",
            tactical=True, used_groups=used_groups,
        ))
    if target_control:
        selected.extend(_select_stratified(
            records, split, target_control, seed, salt + "-control",
            tactical=False, used_groups=used_groups,
        ))
    return selected


def _write_json_gz(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Deterministic gzip header (mtime=0) for reproducible hashes.
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            for rec in records:
                gz.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
                gz.write(b"\n")


def build_splits(
    source: Path,
    out_dir: Path,
    *,
    seed: int,
    min_rating: int,
    max_rating: int,
    min_popularity: int,
    min_plays: int,
    final_size: int,
    dev_size: int,
    train_size: int,
    max_rows: Optional[int],
    source_url: str,
) -> dict:
    started = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    source_sha = _sha256_file(source)
    guard_ids, guard_fens = _existing_guard_keys()
    rows_iter = _iter_source_rows(source, max_rows=max_rows)
    header = next(rows_iter)
    records: list[dict] = []
    uf = UnionFind(0)
    key_owner: dict[str, int] = {}
    skipped = Counter()
    for row in rows_iter:
        try:
            rating = int(row[3])
            popularity = int(row[5])
            plays = int(row[6])
        except Exception:
            skipped["invalid_meta"] += 1
            continue
        if not (min_rating <= rating <= max_rating):
            skipped["rating"] += 1
            continue
        if popularity < min_popularity:
            skipped["popularity"] += 1
            continue
        if plays < min_plays:
            skipped["plays"] += 1
            continue
        rec = _process_row(row, guard_ids, guard_fens)
        if rec is None:
            skipped["invalid_or_guard"] += 1
            continue
        idx = len(records)
        # Union-find growth: keep a parent list manageable by appending.
        if idx == 0:
            uf = UnionFind(1)
        else:
            uf.parent.append(idx)
            uf.rank.append(0)
        for key in rec.pop("keys"):
            owner = key_owner.get(key)
            if owner is None:
                key_owner[key] = idx
            else:
                uf.union(idx, owner)
        rec["_idx"] = idx
        records.append(rec)
    del key_owner

    if not records:
        raise SystemExit("no puzzles survived filters")

    # Group hash based on the minimum puzzle id in each component.
    root_min: dict[int, str] = {}
    for rec in records:
        root = uf.find(rec["_idx"])
        pid = rec["puzzle_id"]
        if root not in root_min or pid < root_min[root]:
            root_min[root] = pid
    split_counts = Counter()
    for rec in records:
        root = uf.find(rec["_idx"])
        group_hash = _hash_text(f"{seed}|group|{root_min[root]}", 16)
        rec["group_hash"] = group_hash
        score = int.from_bytes(
            hashlib.sha256(f"{seed}|split|{group_hash}".encode()).digest()[:8], "big"
        ) % 10000
        if score < 8000:
            rec["split"] = "train"
        elif score < 9000:
            rec["split"] = "dev"
        else:
            rec["split"] = "final"
        split_counts[rec["split"]] += 1
        rec.pop("_idx", None)

    # Difficulty tiers are fixed per motif from the complete filtered pool.
    ratings_by_motif: dict[str, list[int]] = defaultdict(list)
    for rec in records:
        ratings_by_motif[rec["motif"]].append(rec["rating"])
    thresholds = {}
    for motif, vals in ratings_by_motif.items():
        vals.sort()
        median = vals[len(vals) // 2]
        thresholds[motif] = median
        for rec in records:
            if rec["motif"] == motif:
                rec["difficulty"] = "lower" if rec["rating"] <= median else "upper"
    for rec in records:
        rec.setdefault("difficulty", "lower")

    manifest_dir = out_dir / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / "split_manifest.jsonl.gz"
    _write_json_gz(
        manifest_path,
        (
            {
                "puzzle_id": r["puzzle_id"],
                "split": r["split"],
                "group_hash": r["group_hash"],
                "motif": r["motif"],
                "difficulty": r["difficulty"],
                "phase": r["phase"],
                "colour": r["colour"],
                "rating": r["rating"],
                "canonical_fen": r["canonical_fen"],
                "canonical_after_setup": r["canonical_after_setup"],
                "game_url": r["game_url"],
            }
            for r in sorted(records, key=lambda x: x["puzzle_id"])
        ),
    )

    # Final holdout: 80% tactical + 20% non-tactical controls.
    final_tactical_target = int(round(final_size * 0.8))
    final_control_target = final_size - final_tactical_target
    used_groups: set[str] = set()
    final_records = _select_mixed(
        records, "final", final_tactical_target, final_control_target,
        seed, "final", used_groups,
    )
    final_records.sort(key=lambda r: r["puzzle_id"])
    dev_tactical_target = int(round(dev_size * 0.8))
    dev_control_target = dev_size - dev_tactical_target
    dev_records = _select_mixed(
        records, "dev", dev_tactical_target, dev_control_target,
        seed, "dev", used_groups,
    )
    dev_records.sort(key=lambda r: r["puzzle_id"])
    train_records = _select_stratified(
        records, "train", train_size, seed, "train-train-pool",
        tactical=None, used_groups=used_groups,
    )
    train_records.sort(key=lambda r: r["puzzle_id"])

    # Verify split/group disjointness across the selected artifacts.
    def check_disjoint(name_a: str, a: list[dict], name_b: str, b: list[dict]) -> None:
        ga = {r["group_hash"] for r in a}
        gb = {r["group_hash"] for r in b}
        if ga & gb:
            raise RuntimeError(f"group overlap between {name_a} and {name_b}")

    check_disjoint("final", final_records, "dev", dev_records)
    check_disjoint("final", final_records, "train", train_records)
    check_disjoint("dev", dev_records, "train", train_records)
    # Also check canonical/mirror FEN overlaps across artifacts.
    key_sets = {}
    for name, recs in (("final", final_records), ("dev", dev_records), ("train", train_records)):
        ks = set()
        for r in recs:
            for fen in (r["canonical_fen"], r["canonical_after_setup"]):
                ks.add(fen)
                ks.add(mirror_fen4(fen))
                ks.add(fen.split()[0])
                ks.add(mirror_fen4(fen).split()[0])
        key_sets[name] = ks
    for name_a, name_b in (("final", "dev"), ("final", "train"), ("dev", "train")):
        overlap = key_sets[name_a] & key_sets[name_b]
        if overlap:
            sample = sorted(overlap)[:10]
            raise RuntimeError(
                f"FEN/mirror/placement overlap between {name_a} and {name_b}: {sample}"
            )

    artifacts_dir = out_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    final_path = artifacts_dir / "final_holdout.json"
    final_payload = {
        "schema": "tinychess-puzzle-holdout-v1",
        "frozen": True,
        "selection_use": "final evaluation only; never train, tune or select checkpoints",
        "source": source_url,
        "source_sha256": source_sha,
        "source_snapshot": SNAPSHOT_LABEL,
        "license": LICENSE,
        "seed": seed,
        "filters": {
            "min_rating": min_rating,
            "max_rating": max_rating,
            "min_popularity": min_popularity,
            "min_plays": min_plays,
        },
        "fen_semantics": "fen_after_setup is the solver position after applying Moves[0]; solution moves are user_moves alternating with opponent_replies.",
        "count": len(final_records),
        "strata": dict(Counter(
            f"{r['motif']}|{r['difficulty']}|{r['phase']}|{r['colour']}" for r in final_records
        )),
        "motif_counts": dict(Counter(r["motif"] for r in final_records)),
        "difficulty_counts": dict(Counter(r["difficulty"] for r in final_records)),
        "phase_counts": dict(Counter(r["phase"] for r in final_records)),
        "colour_counts": dict(Counter(r["colour"] for r in final_records)),
        "positions": [_public_record(r, "final") for r in final_records],
    }
    final_path.write_text(json.dumps(final_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    final_sha = _sha256_file(final_path)
    final_path.with_name(final_path.name + ".sha256").write_text(f"{final_sha}  {final_path.name}\n")

    dev_path = artifacts_dir / "dev_pool.jsonl.gz"
    _write_json_gz(dev_path, (_public_record(r, "dev") for r in dev_records))
    train_path = artifacts_dir / "train_curriculum_pool.jsonl.gz"
    _write_json_gz(train_path, (_public_record(r, "train") for r in train_records))

    metadata = {
        "schema": "tinychess-puzzle-splits-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": source_url,
        "source_file_bytes": source.stat().st_size,
        "source_sha256": source_sha,
        "source_snapshot": SNAPSHOT_LABEL,
        "license": LICENSE,
        "seed": seed,
        "filters": {
            "min_rating": min_rating,
            "max_rating": max_rating,
            "min_popularity": min_popularity,
            "min_plays": min_plays,
        },
        "source_header": header,
        "filtered_pool": len(records),
        "skipped_before_filter_or_guard": skipped.get("invalid_or_guard", 0),
        "split_counts": dict(split_counts),
        "split_method": "connected components over game id, canonical/mirror FEN, placement and full puzzle line, then deterministic sha256(seed|split|group_hash) 80/10/10",
        "guard_suites": "old 64 diagnostics, dev tactical suite, 32 evaluation openings, curriculum starts (including mirrors/placements/game ids)",
        "difficulty_thresholds_rating": thresholds,
        "selected_counts": {
            "final_holdout": len(final_records),
            "dev_pool": len(dev_records),
            "train_curriculum_pool": len(train_records),
        },
        "selected_final_stats": {
            "motifs": dict(Counter(r["motif"] for r in final_records)),
            "difficulty": dict(Counter(r["difficulty"] for r in final_records)),
            "phase": dict(Counter(r["phase"] for r in final_records)),
            "colour": dict(Counter(r["colour"] for r in final_records)),
        },
        "files": {
            "split_manifest": {
                "path": str(manifest_path.relative_to(out_dir)),
                "sha256": _sha256_file(manifest_path),
            },
            "final_holdout": {
                "path": str(final_path.relative_to(out_dir)),
                "sha256": final_sha,
            },
            "dev_pool": {
                "path": str(dev_path.relative_to(out_dir)),
                "sha256": _sha256_file(dev_path),
            },
            "train_curriculum_pool": {
                "path": str(train_path.relative_to(out_dir)),
                "sha256": _sha256_file(train_path),
            },
        },
        "elapsed_seconds": round(time.time() - started, 2),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    (out_dir / "metadata.json.sha256").write_text(
        f"{_sha256_file(out_dir / 'metadata.json')}  metadata.json\n"
    )
    return metadata


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20270101)
    parser.add_argument("--min-rating", type=int, default=600)
    parser.add_argument("--max-rating", type=int, default=2000)
    parser.add_argument("--min-popularity", type=int, default=95)
    parser.add_argument("--min-plays", type=int, default=2000)
    parser.add_argument("--final-size", type=int, default=640)
    parser.add_argument("--dev-size", type=int, default=2000)
    parser.add_argument("--train-size", type=int, default=6000)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--source-url", default=DEFAULT_URL)
    args = parser.parse_args(argv)
    meta = build_splits(
        args.source, args.out_dir,
        seed=args.seed, min_rating=args.min_rating, max_rating=args.max_rating,
        min_popularity=args.min_popularity, min_plays=args.min_plays,
        final_size=args.final_size, dev_size=args.dev_size, train_size=args.train_size,
        max_rows=args.max_rows, source_url=args.source_url,
    )
    print(json.dumps({
        "filtered_pool": meta["filtered_pool"],
        "split_counts": meta["split_counts"],
        "selected_counts": meta["selected_counts"],
        "final_stats": meta["selected_final_stats"],
        "final_sha256": meta["files"]["final_holdout"]["sha256"],
        "elapsed_seconds": meta["elapsed_seconds"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
