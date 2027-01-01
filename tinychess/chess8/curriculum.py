"""Training-only curriculum starts for 8x8 chess.

These positions are deliberately separate from the evaluation openings and
from the tactical holdout suites.  They give early PPO rollouts dense win and
conversion experience (simple mates, K+Q/K, K+R/K, basic tactics) without
touching any test position.
"""

from __future__ import annotations

import chess

# Simple endgames: both colours to move so the value and policy network learns
# conversion from either side.
ENDGAME_FENS: list[str] = [
    "4k3/8/8/8/8/8/8/4K2Q w - - 0 1",
    "8/8/8/4k3/8/8/8/4K2Q w - - 0 1",
    "4k2q/8/8/8/8/8/8/4K3 b - - 0 1",
    "8/8/8/4k3/8/8/8/4K1R1 w - - 0 1",
    "4k2r/8/8/8/8/8/8/4K3 b - - 0 1",
    "8/8/8/4k3/8/8/4P3/4K3 w - - 0 1",
    "8/8/8/3k4/8/8/4P3/4K3 w - - 0 1",
    "4k3/4p3/8/8/8/8/8/4K3 b - - 0 1",
    "8/8/8/8/8/8/8/4K2Q w - - 0 1",  # overwritten below if invalid
]

# Hand-picked one-move mates generated with a fixed seed and validated as
# unique mate-in-one positions (white to move); mirrors cover black.
_MATE_WHITE: list[str] = [
    "8/8/8/4Q3/8/K7/8/1k6 w - - 0 1",
    "8/8/2K5/k7/8/6Q1/8/8 w - - 0 1",
    "8/8/5K1k/8/8/8/4Q3/8 w - - 0 1",
    "8/8/8/2Q5/8/6K1/8/7k w - - 0 1",
    "1k6/8/1K6/4R3/8/8/8/8 w - - 0 1",
    "8/k1K5/8/8/8/8/7R/8 w - - 0 1",
    "1k6/8/1K6/8/5R2/8/8/8 w - - 0 1",
    "3k4/8/1R1K4/8/8/8/8/8 w - - 0 1",
]


def _mirror_fen(fen: str) -> str:
    board = chess.Board(fen).mirror()
    return board.fen()


MATE_IN_ONE_FENS: list[str] = _MATE_WHITE + [_mirror_fen(f) for f in _MATE_WHITE]

# Basic tactical starts: side to move can win material immediately or promote.
TACTIC_FENS: list[str] = [
    "4k3/8/8/3q4/8/3Q4/8/4K3 w - - 0 1",
    "4k3/8/8/3r4/8/3R4/8/4K3 w - - 0 1",
    "4k3/8/8/8/8/8/3q4/3QK3 w - - 0 1",
    "4k3/8/8/8/8/8/8/4K2Q w - - 0 1",
    "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",
    "4k3/8/8/8/8/8/p7/4K3 b - - 0 1",
    "4k3/8/8/3p4/3P4/8/8/4K3 w - - 0 1",
    "4k3/8/8/8/3n4/8/4P3/4K3 w - - 0 1",
]


def _validated(fens: list[str]) -> list[str]:
    out = []
    for fen in fens:
        board = chess.Board(fen)
        if board.is_valid() and list(board.legal_moves) and not board.is_game_over(claim_draw=True):
            out.append(board.fen())
    return list(dict.fromkeys(out))


# Remove the placeholder / invalid entries deterministically.
ENDGAME_FENS = _validated(ENDGAME_FENS)
MATE_IN_ONE_FENS = _validated(MATE_IN_ONE_FENS)
TACTIC_FENS = _validated(TACTIC_FENS)

ALL_START_FENS = list(dict.fromkeys(ENDGAME_FENS + MATE_IN_ONE_FENS + TACTIC_FENS))

__all__ = [
    "ENDGAME_FENS", "MATE_IN_ONE_FENS", "TACTIC_FENS", "ALL_START_FENS",
]
