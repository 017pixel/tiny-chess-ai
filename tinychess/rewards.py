"""Reward shaping profiles for Tiny Chess.

Every profile combines the game outcome (win / loss / draw) with optional dense
components. The shaping scale (alpha) can be annealed during training so that
early games give dense signal while later games are dominated by the result.

Negamax returns: a move reward belongs to the player who made the move. The
return for the player to move at ply t is
    G_t = r_t - gamma * r_{t+1} + gamma^2 * r_{t+2} - ...
which is computed exactly backwards at the end of each short game.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

from .rules import (
    BISHOP, BLACK, KNIGHT, PAWN, PIECE_VALUES, QUEEN, ROOK, WHITE,
    Move, Position, Terminal,
)

CENTER_SQUARES = frozenset((5, 6, 9, 10))  # b2, c2, b3, c3


@dataclass(frozen=True)
class RewardProfile:
    name: str
    label: str
    description: str
    weights: dict[str, float]
    outcome_weight: float = 1.0
    alpha_start: float = 0.5
    alpha_end: float = 0.1

    def alpha_at(self, games_played: int, decay_games: int) -> float:
        if decay_games <= 0:
            return self.alpha_end
        frac = min(max(games_played / decay_games, 0.0), 1.0)
        return self.alpha_start + (self.alpha_end - self.alpha_start) * frac

    def to_dict(self) -> dict:
        return asdict(self)


PROFILES: dict[str, RewardProfile] = {
    "classic": RewardProfile(
        name="classic",
        label="Ausgewogen",
        description="Sieg dominiert. Dazu kleine Boni für Material, Umwandlung, Schach, Zentrum und Bauernvorstoß.",
        weights={"capture": 1.0, "promotion": 1.0, "check": 0.15, "center": 0.15, "advance": 0.1, "repeat": 0.0},
        alpha_start=0.5,
        alpha_end=0.1,
    ),
    "aggressive": RewardProfile(
        name="aggressive",
        label="Schlagjäger",
        description="Starke Capture- und Schachboni, hohe Alpha-Spanne. Zeigt, wie Reward Shaping Angriffslust formt und wo Schlagjagd kippt.",
        weights={"capture": 2.0, "promotion": 1.0, "check": 0.5, "center": 0.1, "advance": 0.2, "repeat": 0.0},
        alpha_start=0.8,
        alpha_end=0.2,
    ),
    "positional": RewardProfile(
        name="positional",
        label="Stellungsspiel",
        description="Material bleibt wichtig, dazu deutliche Boni für Zentrumskontrolle, Bauernvorstöße und Schach. Wiederholungen kosten Punkte.",
        weights={"capture": 1.0, "promotion": 1.2, "check": 0.2, "center": 0.6, "advance": 0.5, "repeat": -0.05},
        alpha_start=0.6,
        alpha_end=0.15,
    ),
    "win_only": RewardProfile(
        name="win_only",
        label="Nur Ergebnis",
        description="Reine Kontrolle: nur Sieg, Niederlage und Remis zählen, kein Zwischenreward.",
        weights={"capture": 0.0, "promotion": 0.0, "check": 0.0, "center": 0.0, "advance": 0.0, "repeat": 0.0},
        alpha_start=0.0,
        alpha_end=0.0,
    ),
    "chess_aggressive": RewardProfile(
        name="chess_aggressive",
        label="Aggressiv & Sieg",
        description="Sieg zählt voll. Dazu kräftige Boni für Schläge und Schach, kleine Boni für Zentrum und Bauernvorstöße; α sinkt, damit später der Sieg dominiert.",
        weights={"capture": 1.4, "promotion": 0.8, "check": 0.35, "center": 0.15, "advance": 0.1, "repeat": -0.05},
        alpha_start=0.45,
        alpha_end=0.05,
    ),
    "chess_strategic": RewardProfile(
        name="chess_strategic",
        label="Strategisch & Taktisch",
        description="Sieg bleibt das Hauptziel. Zwischenboni bewerten die Änderung einer taktischen Stellung (Material, Figurensicherheit, Entwicklung, Königssicherheit, Bauernstruktur, Gabeln/Fesselungen) statt bloßer Schlagfreude. α sinkt im Training.",
        weights={
            "capture": 0.0, "check": 0.04, "center": 0.0, "advance": 0.0, "repeat": -0.05,
            "material": 1.0, "placement": 1.4, "king_safety": 1.2, "mobility": 1.0,
            "development": 1.2, "pawn_structure": 1.0, "hanging": 1.0, "tactics": 0.5,
            "promotion": 0.8,
        },
        alpha_start=0.3,
        alpha_end=0.03,
    ),
    "chess_potential": RewardProfile(
        name="chess_potential",
        label="Potenzial-Shaping",
        description="Sieg +1, Niederlage −1, Remis 0. Zusätzlich begrenztes, farbsymmetrisches Potenzial-Shaping: Φ wird vor der Differenz auf ±2,5 begrenzt; keine Boni für einzelne Schach-/Gabel-Motive, Figurensicherheit über legale SEE-Drohungen. α sinkt im Training.",
        weights={
            "capture": 0.0, "promotion": 0.0, "check": 0.0, "center": 0.0, "advance": 0.0, "repeat": 0.0,
            "material": 1.0, "placement": 0.7, "king_safety": 0.6, "mobility": 0.8,
            "development": 0.6, "pawn_structure": 0.7, "hanging": 0.6, "tactics": 0.0,
        },
        alpha_start=0.20,
        alpha_end=0.02,
    ),
}

DEFAULT_PROFILE = "classic"
COMPONENT_NAMES = ("capture", "promotion", "check", "center", "advance", "repeat")


def get_profile(name: str) -> RewardProfile:
    if name not in PROFILES:
        raise KeyError(f"unknown reward profile {name!r}; available: {', '.join(PROFILES)}")
    return PROFILES[name]


def profiles_as_dicts() -> list[dict]:
    return [p.to_dict() for p in PROFILES.values()]


def _center_count(board: tuple[int, ...] | list[int], color: int) -> int:
    sign = 1 if color == WHITE else -1
    count = 0
    for sq in CENTER_SQUARES:
        p = board[sq]
        if p != 0 and (p > 0) == (color == WHITE) and abs(p) != PAWN:
            count += 1
    return count


def move_features(
    pos_before: Position,
    move: Move,
    pos_after: Position,
    gives_check: bool,
    repeated: bool,
) -> dict[str, float]:
    """Raw, unweighted, unscaled features of one move from the mover's view."""
    frm, to, promo = move
    mover = pos_before.turn
    captured_piece = pos_before.board[to]
    moved_piece = pos_before.board[frm]

    capture = PIECE_VALUES[abs(captured_piece)] / 21.0 if captured_piece != 0 else 0.0
    promotion = (PIECE_VALUES[promo] - PIECE_VALUES[PAWN]) / 21.0 if promo else 0.0
    check = 1.0 if gives_check else 0.0
    center = (_center_count(pos_after.board, mover) - _center_count(pos_before.board, mover)) / 4.0
    advance = 0.0
    if abs(moved_piece) == PAWN:
        direction = 1 if mover == WHITE else -1
        advance = direction * (to // 4 - frm // 4) / 3.0
    repeat = 1.0 if repeated else 0.0
    return {
        "capture": capture,
        "promotion": promotion,
        "check": check,
        "center": center,
        "advance": advance,
        "repeat": repeat,
    }


def weighted_step_reward(
    profile: RewardProfile,
    features: dict[str, float],
    alpha: float,
) -> tuple[float, dict[str, float]]:
    """Return (scaled shaping reward, weighted components before alpha)."""
    weighted = {name: profile.weights.get(name, 0.0) * features.get(name, 0.0) for name in COMPONENT_NAMES}
    return alpha * sum(weighted.values()), weighted


def outcome_reward(profile: RewardProfile, terminal: Terminal, mover: int) -> float:
    """Outcome reward for the player who made the final move."""
    if terminal.winner is None:
        return 0.0
    return profile.outcome_weight if terminal.winner == mover else 0.0


def negamax_returns(step_rewards: list[float], gamma: float = 1.0) -> list[float]:
    """Exact discounted negamax returns G_t = r_t - gamma * G_{t+1}."""
    returns = [0.0] * len(step_rewards)
    running = 0.0
    for t in range(len(step_rewards) - 1, -1, -1):
        running = step_rewards[t] - gamma * running
        returns[t] = running
    return returns


__all__ = [
    "RewardProfile", "PROFILES", "DEFAULT_PROFILE", "COMPONENT_NAMES",
    "get_profile", "profiles_as_dicts", "move_features", "weighted_step_reward",
    "outcome_reward", "negamax_returns",
]
