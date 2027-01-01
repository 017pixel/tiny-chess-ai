"""Reward features for 8x8 chess, using the shared zero-sum return math.

Two families of profiles are supported:

* Legacy profiles (``chess_aggressive``) keep their original hand-shaped
  features.  Their numbers stay comparable with already trained checkpoints.
* Strategic profiles (``chess_strategic``) reward the change of a relative,
  tactical static evaluation instead of rewarding raw captures.  A queen
  sacrifice for a pawn therefore becomes strongly negative, while saving an
  attacked piece, developing, castling, center control and verified tactical
  motifs (forks, pins, forcing checks) receive a bounded positive signal.
"""

from __future__ import annotations

import math

import chess

from ..rewards import COMPONENT_NAMES, RewardProfile, negamax_returns, weighted_step_reward
from .encoding import repetition_flag
from .rules import PIECE_VALUES

CENTER_SQUARES = frozenset((27, 28, 35, 36))  # d4, e4, d5, e5
POTENTIAL_KEYS = (
    "material", "placement", "king_safety", "mobility",
    "development", "pawn_structure", "hanging",
)
POTENTIAL_MAX = 2.5  # |Phi| is bounded before any potential difference
POTENTIAL_SCALE = 4.0  # pawn units -> normalized potential units

# Relative piece values used by the strategic evaluation (pawn = 1.0).
CHESS8_VALUES = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.2,
    chess.BISHOP: 3.3,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}

STRATEGIC_COMPONENTS = (
    "material", "placement", "king_safety", "mobility", "development",
    "pawn_structure", "hanging", "tactics",
)
KEY_ORDER = ("capture", "promotion", "check", "center", "advance", "repeat") + STRATEGIC_COMPONENTS
EVAL_SCALE = 4.0  # one pawn of evaluation change -> 0.25 feature units
MAX_STRATEGIC_RAW = 2.5  # bound dense shaping to +/-0.75 at alpha=0.3

# Rays for pinned-piece detection, precomputed once per square.
_RAYS: dict[int, list[list[int]]] = {}
for _sq in chess.SQUARES:
    _f, _r = chess.square_file(_sq), chess.square_rank(_sq)
    _lines = []
    for _df, _dr in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
        _line = []
        _nf, _nr = _f + _df, _r + _dr
        while 0 <= _nf < 8 and 0 <= _nr < 8:
            _line.append(chess.square(_nf, _nr))
            _nf += _df
            _nr += _dr
        if _line:
            _lines.append(_line)
    _RAYS[_sq] = _lines


def is_strategic_profile(profile: RewardProfile) -> bool:
    return profile.name.startswith("chess_strategic")


def is_potential_profile(profile: RewardProfile) -> bool:
    return profile.name.startswith("chess_potential")


def component_names(profile: RewardProfile) -> tuple[str, ...]:
    if is_potential_profile(profile):
        return tuple(k for k in POTENTIAL_KEYS if k in profile.weights)
    if not is_strategic_profile(profile):
        return tuple(COMPONENT_NAMES)
    return tuple(k for k in KEY_ORDER if k in profile.weights)


# ---------------------------------------------------------------------------
# Static evaluation in pawn units (White perspective, positive = good for White)
# ---------------------------------------------------------------------------

def _piece_square(piece_type: int, color: bool, sq: int, phase: float) -> float:
    """Small formula-based piece-square term; no opening book or rote moves."""
    file = chess.square_file(sq)
    rank = chess.square_rank(sq)
    own_rank = rank if color == chess.WHITE else 7 - rank
    center_file = 3.5 - abs(file - 3.5)
    center_rank = 3.5 - abs(own_rank - 3.5)
    if piece_type == chess.PAWN:
        return 0.04 * own_rank + 0.04 * center_file
    if piece_type == chess.KNIGHT:
        return 0.07 * (center_file + center_rank) - 0.015 * own_rank
    if piece_type == chess.BISHOP:
        return 0.055 * (center_file + center_rank) + 0.03 * (1.0 if center_file > 2.0 else 0.0)
    if piece_type == chess.ROOK:
        return 0.035 * own_rank - 0.02 * center_file
    if piece_type == chess.QUEEN:
        return 0.02 * (center_file + center_rank)
    return 0.0


def _game_phase(board: chess.Board) -> float:
    npm = 0.0
    for piece in board.piece_map().values():
        if piece.piece_type != chess.PAWN and piece.piece_type != chess.KING:
            npm += CHESS8_VALUES[piece.piece_type]
    return min(1.0, max(0.0, (npm - 12.0) / 45.0))


def _king_safety(board: chess.Board, color: bool, phase: float) -> float:
    sq = board.king(color)
    if sq is None:
        return 0.0
    file = chess.square_file(sq)
    rank = chess.square_rank(sq)
    own_rank = rank if color == chess.WHITE else 7 - rank
    value = 0.0
    if phase > 0.4:
        home_castled = (chess.G1, chess.C1) if color == chess.WHITE else (chess.G8, chess.C8)
        if sq in home_castled:
            value += 0.25
        elif own_rank == 0:
            value += 0.04
        else:
            value -= 0.14
        shield_rank = rank + (1 if color == chess.WHITE else -1)
        if 0 <= shield_rank < 8:
            for f in range(max(0, file - 1), min(8, file + 2)):
                piece = board.piece_at(chess.square(f, shield_rank))
                if piece is not None and piece.color == color and piece.piece_type == chess.PAWN:
                    value += 0.08
                else:
                    value -= 0.045
        # Missing own pawn on the king file or adjacent files opens attacking lines.
        for f in range(max(0, file - 1), min(8, file + 2)):
            own_pawn = False
            any_pawn = False
            for r in range(8):
                piece = board.piece_at(chess.square(f, r))
                if piece is not None and piece.piece_type == chess.PAWN:
                    any_pawn = True
                    if piece.color == color:
                        own_pawn = True
            if not own_pawn:
                value -= 0.10 if not any_pawn else 0.05
        attackers = board.attackers(not color, sq)
        value -= 0.16 * len(attackers)
    else:
        center_file = 3.5 - abs(file - 3.5)
        center_rank = 3.5 - abs(rank - 3.5)
        value += 0.04 * (center_file + center_rank)
    return value


def _pawn_structure(board: chess.Board, color: bool) -> float:
    pawns = list(board.pieces(chess.PAWN, color))
    enemy_pawns = list(board.pieces(chess.PAWN, not color))
    if not pawns:
        return 0.0
    files: dict[int, list[int]] = {}
    for sq in pawns:
        files.setdefault(chess.square_file(sq), []).append(chess.square_rank(sq))
    value = 0.0
    enemy_files: dict[int, list[int]] = {}
    for sq in enemy_pawns:
        enemy_files.setdefault(chess.square_file(sq), []).append(chess.square_rank(sq))
    for f, ranks in files.items():
        if len(ranks) > 1:
            value -= 0.15 * (len(ranks) - 1)
        neighbours = any(g in files for g in (f - 1, f + 1))
        if not neighbours:
            value -= 0.12
        for r in ranks:
            passed = True
            for g in range(max(0, f - 1), min(8, f + 2)):
                for er in enemy_files.get(g, ()):
                    if (color == chess.WHITE and er > r) or (color == chess.BLACK and er < r):
                        passed = False
                        break
                if not passed:
                    break
            if passed:
                own_rank = r if color == chess.WHITE else 7 - r
                value += 0.18 + 0.05 * own_rank
    return value


def _legal_attackers_to(board: chess.Board, target: int, side: bool, limit: int = 8) -> list[tuple[float, chess.Move]]:
    """Legal captures on ``target`` for ``side``, cheapest attacker first.

    ``board.turn`` must equal ``side``.  Testing every candidate with
    ``Board.is_legal`` filters pinned pieces, illegal king captures and
    captures that leave the own king in check, so pseudo attacks no longer
    count as threats.
    """
    out: list[tuple[float, chess.Move]] = []
    if board.turn != side:
        return out
    for from_sq in board.attackers(side, target):
        piece = board.piece_at(from_sq)
        if piece is None:
            continue
        promo = None
        if piece.piece_type == chess.PAWN and chess.square_rank(target) in (0, 7):
            promo = chess.QUEEN
        move = chess.Move(from_sq, target, promotion=promo)
        if board.is_legal(move):
            out.append((CHESS8_VALUES[piece.piece_type], move))
            if len(out) >= limit:
                break
    out.sort(key=lambda item: item[0])
    return out


def _capture_gain(board: chess.Board, target: int, side: bool, depth: int = 0, max_depth: int = 6) -> float:
    """SEE-style net material gain for the side to move capturing on ``target``.

    The capture is optional, so the result is never negative.  Legal-move
    filtering makes the exchange exact for pins and king safety up to the
    bounded recapture depth.
    """
    victim = board.piece_at(target)
    if victim is None or victim.color == side:
        return 0.0
    attackers = _legal_attackers_to(board, target, side)
    if not attackers:
        return 0.0
    _, move = attackers[0]
    captured = CHESS8_VALUES[victim.piece_type]
    board.push(move)
    reply = _capture_gain(board, target, not side, depth + 1, max_depth) if depth < max_depth else 0.0
    board.pop()
    return max(0.0, captured - reply)


def _exposure_value(board: chess.Board, side: bool) -> float:
    enemy = not side
    if not board.occupied_co[side]:
        return 0.0
    work = board.copy(stack=False)
    work.turn = enemy
    total = 0.0
    for sq in chess.scan_reversed(board.occupied_co[side] & ~board.kings):
        piece = board.piece_at(sq)
        if piece is None or piece.piece_type == chess.KING:
            continue
        if not board.attackers(enemy, sq):
            continue
        gain = _capture_gain(work, sq, enemy)
        if gain > 0.0:
            total += gain
    return total


def _loose_material(board: chess.Board, side: bool) -> float:
    """Material of ``side`` exposed to a *legal* favourable enemy capture.

    Unlike the earlier geometric version this uses legal captures and a
    bounded SEE exchange, so a pinned bishop or an enemy king cannot create a
    phantom hanging piece.
    """
    return _exposure_value(board, side)


def position_parts(board: chess.Board, legal_count: int | None = None) -> dict[str, float]:
    """Return White-perspective evaluation terms in pawn units."""
    phase = _game_phase(board)
    material = placement = mobility = development = king = pawns = 0.0
    for sq, piece in board.piece_map().items():
        sign = 1.0 if piece.color == chess.WHITE else -1.0
        ptype = piece.piece_type
        material += sign * CHESS8_VALUES[ptype]
        if ptype != chess.KING:
            placement += sign * _piece_square(ptype, piece.color, sq, phase)
        # Cheap activity term: number of attacked squares per piece.
        if ptype in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
            mobility += sign * 0.004 * len(board.attacks(sq))
        elif ptype == chess.PAWN:
            mobility += sign * 0.002 * len(board.attacks(sq))
    # Development: minor pieces off the home rank and central pawns advanced.
    if phase > 0.35:
        for color in (chess.WHITE, chess.BLACK):
            sign = 1.0 if color == chess.WHITE else -1.0
            home_rank = 0 if color == chess.WHITE else 7
            for sq in (chess.B1, chess.G1, chess.C1, chess.F1) if color == chess.WHITE else (chess.B8, chess.G8, chess.C8, chess.F8):
                piece = board.piece_at(sq)
                if piece is not None and piece.color == color and piece.piece_type in (chess.KNIGHT, chess.BISHOP):
                    development -= sign * 0.12
            # castled rook/king are rewarded through king safety; central pawns.
            for sq in (chess.D2, chess.E2) if color == chess.WHITE else (chess.D7, chess.E7):
                piece = board.piece_at(sq)
                if piece is None or piece.color != color or piece.piece_type != chess.PAWN:
                    development += sign * 0.04
    for color in (chess.WHITE, chess.BLACK):
        sign = 1.0 if color == chess.WHITE else -1.0
        king += sign * _king_safety(board, color, phase)
        pawns += sign * _pawn_structure(board, color)
    hanging = _loose_material(board, chess.BLACK) - _loose_material(board, chess.WHITE)
    return {
        "material": material,
        "placement": placement,
        "king_safety": king,
        "mobility": mobility,
        "development": development,
        "pawn_structure": pawns,
        "hanging": hanging,
        "tactics": 0.0,
    }


# ---------------------------------------------------------------------------
# Per-move features
# ---------------------------------------------------------------------------

def move_motifs(
    board_before: chess.Board,
    move: chess.Move,
    board_after: chess.Board,
    gives_check: bool,
    moves_after: int | None,
) -> set[str]:
    """Verified geometric motifs created by a move (no heuristic guesswork)."""
    mover = board_before.turn
    moved_piece = board_before.piece_at(move.from_square)
    if moved_piece is None:
        return set()
    motifs: set[str] = set()
    if gives_check:
        motifs.add("check")
    moved_value = CHESS8_VALUES[moved_piece.piece_type]
    enemy = not mover
    attacked = board_after.attacks(move.to_square) & board_after.occupied_co[enemy]
    attacked_values = []
    for sq in attacked:
        piece = board_after.piece_at(sq)
        if piece is not None and piece.piece_type != chess.KING:
            attacked_values.append(CHESS8_VALUES[piece.piece_type])
    if attacked_values:
        total = sum(attacked_values)
        if (len(attacked_values) >= 2 and total > moved_value and max(attacked_values) >= 1.0) or (
            gives_check and len(attacked_values) >= 1 and total >= moved_value
        ):
            motifs.add("fork")
    if moved_piece.piece_type in (chess.BISHOP, chess.ROOK, chess.QUEEN):
        for line in _RAYS[move.to_square]:
            first = None
            for sq in line:
                piece = board_after.piece_at(sq)
                if piece is None:
                    continue
                if first is None:
                    if piece.color != enemy or piece.piece_type == chess.KING:
                        break
                    first = piece
                else:
                    if piece.color == enemy and piece.piece_type == chess.KING:
                        motifs.add("pin")
                    break
            if "pin" in motifs:
                break
    if gives_check and moves_after is not None and 0 < moves_after <= 2:
        motifs.add("forcing")
    return motifs


def _move_tactics(
    board_before: chess.Board,
    move: chess.Move,
    board_after: chess.Board,
    gives_check: bool,
    moves_after: int | None,
) -> float:
    motifs = move_motifs(board_before, move, board_after, gives_check, moves_after)
    score = 0.0
    if "check" in motifs:
        score += 0.15
    if "fork" in motifs:
        score += 0.35
    if "pin" in motifs:
        score += 0.25
    if "forcing" in motifs:
        score += 0.15
    return min(score, 0.9)


def strategic_features(
    board_before: chess.Board,
    move: chess.Move,
    board_after: chess.Board,
    captured_type: int,
    gives_check: bool,
    repeated: bool,
    moves_after: int | None = None,
    parts_before: dict[str, float] | None = None,
    parts_after: dict[str, float] | None = None,
) -> dict[str, float]:
    """Raw, unweighted, scaled features of one move from the mover's view."""
    mover = board_before.turn
    sign = 1.0 if mover == chess.WHITE else -1.0
    before = parts_before if parts_before is not None else position_parts(board_before)
    after = parts_after if parts_after is not None else position_parts(board_after)
    feats: dict[str, float] = {}
    for key in ("material", "placement", "king_safety", "mobility", "development", "pawn_structure", "hanging"):
        feats[key] = sign * (after.get(key, 0.0) - before.get(key, 0.0)) / EVAL_SCALE
    feats["promotion"] = (CHESS8_VALUES.get(move.promotion, 0.0) - 1.0) / 9.0 if move.promotion else 0.0
    feats["check"] = 1.0 if gives_check else 0.0
    feats["repeat"] = 1.0 if repeated else 0.0
    feats["tactics"] = _move_tactics(board_before, move, board_after, gives_check, moves_after)
    return feats


def move_features(
    board_before: chess.Board,
    move: chess.Move,
    board_after: chess.Board,
    captured_type: int,
    gives_check: bool,
    repeated: bool,
) -> dict[str, float]:
    """Legacy hand-shaped features of one move from the mover's view."""
    mover = board_before.turn
    capture = PIECE_VALUES.get(captured_type, 0) / 9.0 if captured_type else 0.0
    promotion = (PIECE_VALUES.get(move.promotion, 0) - PIECE_VALUES[chess.PAWN]) / 9.0 if move.promotion else 0.0
    check = 1.0 if gives_check else 0.0

    def center_count(board: chess.Board, color: bool) -> int:
        count = 0
        for sq in CENTER_SQUARES:
            piece = board.piece_at(sq)
            if piece is not None and piece.color == color and piece.piece_type not in (chess.PAWN, chess.KING):
                count += 1
        return count

    center = (center_count(board_after, mover) - center_count(board_before, mover)) / 4.0
    advance = 0.0
    moved = board_before.piece_at(move.from_square)
    if moved is not None and moved.piece_type == chess.PAWN:
        from_rank = chess.square_rank(move.from_square)
        to_rank = chess.square_rank(move.to_square)
        progress = (to_rank - from_rank) if mover == chess.WHITE else (from_rank - to_rank)
        advance = progress / 5.0
    repeat = 1.0 if repeated else 0.0
    return {
        "capture": capture,
        "promotion": promotion,
        "check": check,
        "center": center,
        "advance": advance,
        "repeat": repeat,
    }


def reward_from_features(
    profile: RewardProfile,
    features: dict[str, float],
    alpha: float,
) -> tuple[float, dict[str, float], dict[str, float]]:
    """Return (scaled shaping reward, applied components, raw weighted parts).

    For strategic profiles the total raw reward is clipped.  The returned
    ``scaled`` components are attributed proportionally to the clipped total,
    so they sum exactly to the reward that actually enters training and the
    dashboard no longer shows unclipped components.
    """
    weighted: dict[str, float] = {}
    for name in component_names(profile):
        w = profile.weights.get(name, 0.0)
        if w != 0.0:
            weighted[name] = w * features.get(name, 0.0)
    raw = sum(weighted.values())
    applied = raw
    if is_strategic_profile(profile):
        applied = max(-MAX_STRATEGIC_RAW, min(MAX_STRATEGIC_RAW, raw))
    if abs(raw) > 1e-12:
        factor = applied / raw
    else:
        factor = 1.0
    scaled = {name: alpha * value * factor for name, value in weighted.items()}
    return alpha * applied, scaled, weighted


def potential_white(
    profile: RewardProfile,
    parts: dict[str, float],
) -> tuple[float, dict[str, float], float]:
    """Bounded White-perspective potential and normalized raw term values.

    The potential is clamped via ``POTENTIAL_MAX * tanh(raw / POTENTIAL_MAX)``
    *before* any difference is taken.  Returned terms sum to the pre-clamp
    normalized raw potential.
    """
    terms: dict[str, float] = {}
    for name in component_names(profile):
        w = profile.weights.get(name, 0.0)
        if w != 0.0:
            terms[name] = w * float(parts.get(name, 0.0)) / POTENTIAL_SCALE
    raw = sum(terms.values())
    phi = POTENTIAL_MAX * math.tanh(raw / POTENTIAL_MAX)
    return phi, terms, raw


def potential_step_reward(
    profile: RewardProfile,
    before_parts: dict[str, float],
    after_parts: dict[str, float],
    mover_is_white: bool,
    terminal_reason: str | None,
    bootstrap_truncation: bool,
    gamma: float,
    alpha: float,
) -> tuple[float, dict[str, float], dict[str, float]]:
    """Potential-based shaping for one move from the mover's perspective.

    For a true terminal transition the potential of the finished game is zero
    (standard absorption).  A ply-cap truncation is treated as a normal
    non-terminal transition when ``bootstrap_truncation`` is enabled, matching
    value bootstrapping in the PPO return calculation.  The telescoping
    identity is verified in the tests.
    """
    before_phi, before_terms, before_raw = potential_white(profile, before_parts)
    after_phi, after_terms, after_raw = potential_white(profile, after_parts)
    sign = 1.0 if mover_is_white else -1.0
    truncation = terminal_reason == "ply_cap"
    terminal_zero = terminal_reason is not None and not (truncation and bootstrap_truncation)
    p_before = sign * before_phi
    if terminal_zero:
        p_after_for_mover = 0.0
        raw_terms = {k: -sign * v for k, v in before_terms.items()}
        raw_delta = -sign * before_raw
    else:
        p_after_for_mover = sign * after_phi
        raw_terms = {k: sign * (gamma * after_terms.get(k, 0.0) - before_terms.get(k, 0.0)) for k in before_terms}
        raw_delta = sign * (gamma * after_raw - before_raw)
    shaping = gamma * p_after_for_mover - p_before
    if abs(raw_delta) > 1e-12:
        factor = shaping / raw_delta
    else:
        factor = 0.0
    scaled = {k: alpha * v * factor for k, v in raw_terms.items()}
    reward = alpha * shaping
    # If the raw terms cancel but the bounded potential does not, keep the
    # accounting exact on the first component.
    residue = reward - sum(scaled.values())
    if abs(residue) > 1e-12 and scaled:
        first = next(iter(scaled))
        scaled[first] += residue
    return reward, scaled, raw_terms


def step_reward(
    profile: RewardProfile,
    features: dict[str, float],
    alpha: float,
) -> tuple[float, dict[str, float]]:
    """Return (scaled shaping reward, weighted components)."""
    if is_strategic_profile(profile):
        reward, scaled, _ = reward_from_features(profile, features, alpha)
        return reward, scaled
    weighted = {name: profile.weights.get(name, 0.0) * features.get(name, 0.0) for name in COMPONENT_NAMES}
    return alpha * sum(weighted.values()), weighted


def static_eval(board: chess.Board) -> float:
    """Total static evaluation in pawns from White's perspective."""
    parts = position_parts(board)
    return sum(parts[k] for k in ("material", "placement", "king_safety", "mobility", "development", "pawn_structure", "hanging"))


__all__ = [
    "CENTER_SQUARES", "CHESS8_VALUES", "STRATEGIC_COMPONENTS", "KEY_ORDER",
    "POTENTIAL_KEYS", "POTENTIAL_MAX", "POTENTIAL_SCALE",
    "EVAL_SCALE", "MAX_STRATEGIC_RAW", "is_strategic_profile", "is_potential_profile",
    "component_names", "position_parts", "static_eval", "move_motifs",
    "strategic_features", "move_features", "reward_from_features",
    "potential_white", "potential_step_reward",
    "step_reward", "weighted_step_reward", "negamax_returns", "repetition_flag",
]
