"""Rule correctness tests: independent reference move generator, perft, special rules."""

from __future__ import annotations

import random

import pytest

from tinychess.encoding import (
    ACTION_SIZE, action_index, encode_position, index_to_action, legal_mask,
)
from tinychess.rewards import (
    PROFILES, move_features, negamax_returns, outcome_reward, weighted_step_reward,
)
from tinychess.rules import (
    BLACK, BISHOP, EMPTY, KING, KNIGHT, PAWN, QUEEN, ROOK, WHITE,
    Position, apply_move, in_check, initial_position, is_attacked, legal_moves,
    move_to_uci, new_game, parse_uci, perft, position_from_rows, replay,
)


# ---------------------------------------------------------------------------
# Independent, slow reference implementation used only in tests
# ---------------------------------------------------------------------------

def ref_attacked(board, sq, by_color):
    sign = 1 if by_color == WHITE else -1
    br, bf = divmod(sq, 4)

    def at(r, f):
        if 0 <= r < 4 and 0 <= f < 4:
            return board[r * 4 + f]
        return None

    # iterate over every enemy piece and test whether it could move to sq ignoring checks
    for s, p in enumerate(board):
        if p == 0 or (p > 0) != (by_color == WHITE):
            continue
        r, f = divmod(s, 4)
        t = abs(p)
        if t == PAWN:
            dr = 1 if by_color == WHITE else -1
            if r + dr == br and abs(f - bf) == 1:
                return True
        elif t == KNIGHT:
            if sorted((abs(r - br), abs(f - bf))) == [1, 2]:
                return True
        elif t == KING:
            if max(abs(r - br), abs(f - bf)) == 1:
                return True
        elif t in (ROOK, BISHOP, QUEEN):
            dr = (br > r) - (br < r)
            df = (bf > f) - (bf < f)
            straight = dr == 0 or df == 0
            diag = abs(br - r) == abs(bf - f)
            if t == ROOK and not straight:
                continue
            if t == BISHOP and not diag:
                continue
            if t == QUEEN and not (straight or diag):
                continue
            if not straight and not diag:
                continue
            if dr == 0 and df == 0:
                continue
            nr, nf = r + dr, f + df
            blocked = False
            while (nr, nf) != (br, bf):
                if at(nr, nf) != 0:
                    blocked = True
                    break
                nr += dr
                nf += df
            if not blocked:
                return True
    return False


def ref_legal_moves(pos: Position):
    out = []
    for frm, piece in enumerate(pos.board):
        if piece == 0 or (piece > 0) != (pos.turn == WHITE):
            continue
        t = abs(piece)
        r, f = divmod(frm, 4)
        targets = []
        if t == PAWN:
            dr = 1 if pos.turn == WHITE else -1
            if 0 <= r + dr < 4:
                if pos.board[(r + dr) * 4 + f] == 0:
                    targets.append(((r + dr) * 4 + f, 0))
                for df in (-1, 1):
                    nf = f + df
                    if 0 <= nf < 4:
                        to = (r + dr) * 4 + nf
                        tp = pos.board[to]
                        if tp != 0 and (tp > 0) != (pos.turn == WHITE) and abs(tp) != KING:
                            targets.append((to, 0))
        elif t == KNIGHT:
            for dr, df in ((1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)):
                nr, nf = r + dr, f + df
                if 0 <= nr < 4 and 0 <= nf < 4:
                    targets.append((nr * 4 + nf, 0))
        elif t == KING:
            for dr in (-1, 0, 1):
                for df in (-1, 0, 1):
                    if dr or df:
                        nr, nf = r + dr, f + df
                        if 0 <= nr < 4 and 0 <= nf < 4:
                            targets.append((nr * 4 + nf, 0))
        else:
            dirs = []
            if t in (ROOK, QUEEN):
                dirs += [(1, 0), (-1, 0), (0, 1), (0, -1)]
            if t in (BISHOP, QUEEN):
                dirs += [(1, 1), (1, -1), (-1, 1), (-1, -1)]
            for dr, df in dirs:
                nr, nf = r + dr, f + df
                while 0 <= nr < 4 and 0 <= nf < 4:
                    tp = pos.board[nr * 4 + nf]
                    if tp == 0:
                        targets.append((nr * 4 + nf, 0))
                    else:
                        if (tp > 0) != (pos.turn == WHITE) and abs(tp) != KING:
                            targets.append((nr * 4 + nf, 0))
                        break
                    nr += dr
                    nf += df
        for to, promo in targets:
            if promo == 0 and t == PAWN and (to // 4 == (3 if pos.turn == WHITE else 0)):
                promos = (QUEEN, ROOK, KNIGHT, BISHOP)
            elif promo != 0:
                promos = (promo,)
            else:
                promos = (0,)
            for pr in promos:
                tp = pos.board[to]
                if tp != 0 and (tp > 0) == (pos.turn == WHITE):
                    continue
                if tp != 0 and abs(tp) == KING:
                    continue
                new_board = list(pos.board)
                new_board[frm] = 0
                new_board[to] = (pr if pr else piece) if piece > 0 else -(pr if pr else -piece)
                # Pawn promotion mixed signs
                if pr:
                    new_board[to] = pr if piece > 0 else -pr
                own_king = next(i for i, p in enumerate(new_board) if p == (KING if pos.turn == WHITE else -KING))
                if not ref_attacked(new_board, own_king, 1 - pos.turn):
                    out.append((frm, to, pr))
    return sorted(out)


def test_initial_position_layout():
    pos = initial_position()
    assert move_to_uci((2, 10, 0)) == "c1c3"
    assert parse_uci("c1c3") == (2, 10, 0)
    rows = [pos.board[i:i + 4] for i in range(0, 16, 4)]
    assert rows[0] == (KNIGHT, ROOK, QUEEN, KING)
    assert rows[1] == (PAWN, PAWN, PAWN, PAWN)
    assert rows[2] == (-PAWN, -PAWN, -PAWN, -PAWN)
    assert rows[3] == (-KNIGHT, -ROOK, -QUEEN, -KING)
    # The default start must not be mate in one.
    for m in legal_moves(pos):
        child = apply_move(pos, m)
        assert legal_moves(child), f"start position has mate in one: {move_to_uci(m)}"


def test_initial_position_matches_reference():
    pos = initial_position()
    assert sorted(legal_moves(pos)) == ref_legal_moves(pos)
    # Pawns block each other, so the first moves are captures and knight jumps.
    assert len(legal_moves(pos)) > 0
    for m in legal_moves(pos):
        frm, to, promo = m
        assert promo == 0
        assert pos.board[to] != 0 or abs(pos.board[frm]) == KNIGHT


def test_random_positions_match_reference():
    rng = random.Random(7)
    pos = initial_position()
    for _ in range(120):
        moves = legal_moves(pos)
        if not moves:
            pos = initial_position()
            continue
        assert sorted(moves) == ref_legal_moves(pos)
        pos = apply_move(pos, rng.choice(moves))


def test_perft_matches_reference_movegen():
    pos = initial_position()
    assert perft(pos, 1) == len(ref_legal_moves(pos))
    assert perft(pos, 2) == sum(len(ref_legal_moves(apply_move(pos, m))) for m in legal_moves(pos))
    # consistency: perft(3) from reference expansion of depth 2
    depth = 3
    expected = 0
    for m1 in legal_moves(pos):
        p1 = apply_move(pos, m1)
        for m2 in legal_moves(p1):
            p2 = apply_move(p1, m2)
            expected += len(ref_legal_moves(p2))
    assert perft(pos, depth) == expected


def test_checkmate_and_stalemate_detection():
    # Back-rank style mate: black king a4 blocked by own pawn a3, white queen b3 gives mate?
    # Position: black king a4, black pawn a3, white king c2, white queen b3, white to move not needed.
    pos = position_from_rows(["k...", "p...", "..K.", ".Q.."], turn=BLACK)
    # Verify with engine and reference: black to move
    legal = legal_moves(pos)
    assert sorted(legal) == ref_legal_moves(pos)
    # Find a checkmate position via search: white queen b2, white king c2, black king a4, black pawn a3, black to move
    pos = position_from_rows(["k...", "p...", "..K.", ".Q.."], turn=WHITE)
    # white Qb1-b4? Let's simply test that a known mate position is detected.
    mate = position_from_rows(["k...", "p...", "..K.", ".Q.."], turn=BLACK)
    # Check whether this is already mate (Qb3 attacks a4 along diagonal b3-a4)
    if not legal_moves(mate):
        assert in_check(mate, BLACK)
    # Construct a unambiguous mate: black king a4, own pawn a3 and b4? White king c2, white queen b3...
    # Use search to find a mate-in-1 from a simple position instead.
    pos = position_from_rows(["k...", "....", ".QK.", "...."], turn=WHITE)
    mate_move = None
    for m in legal_moves(pos):
        child = apply_move(pos, m)
        if not legal_moves(child) and in_check(child, child.turn):
            mate_move = m
    assert mate_move is not None
    child = apply_move(pos, mate_move)
    assert not legal_moves(child) and in_check(child, BLACK)


def test_stalemate_detection():
    # Black king a4, white king c3, white queen b2? Find stalemate by brute force over simple positions.
    found = False
    for wk in range(16):
        for wq in range(16):
            if wk == wq:
                continue
            board = [0] * 16
            board[0] = -KING  # black king a4
            board[wk] = KING
            board[wq] = QUEEN
            # remove accidentally overwritten piece
            if wk == 0 or wq == 0:
                continue
            pos = Position(tuple(board), BLACK, 0)
            if not legal_moves(pos) and not in_check(pos, BLACK):
                found = True
                break
        if found:
            break
    assert found


def test_promotion_generates_four_choices():
    # White pawn c3, black king d4 far enough away, c4 is empty.
    pos = position_from_rows(["...k", "..P.", "....", "K..."], turn=WHITE)
    moves = legal_moves(pos)
    assert sorted(moves) == ref_legal_moves(pos)
    promo_moves = [m for m in moves if m[0] == 10 and m[1] == 14]
    assert len(promo_moves) == 4
    assert sorted(m[2] for m in promo_moves) == sorted((QUEEN, ROOK, KNIGHT, BISHOP))
    for m in promo_moves:
        child = apply_move(pos, m)
        assert abs(child.board[14]) == m[2]
        assert child.halfmove == 0


def test_no_castling_no_en_passant_no_double_pawn():
    # White pawn on b2 cannot move two squares, black pawn adjacent does not allow en passant.
    pos = initial_position()
    assert (5, 13, 0) not in legal_moves(pos)  # b2-b4 not legal
    pos = position_from_rows(["....", "....", ".p..", ".P.."], turn=WHITE)
    # b2 blocked by black pawn b3, captures? none; knight absent
    assert legal_moves(pos) == ref_legal_moves(pos)


def test_pin_and_king_safety():
    # White king a1, white rook a2, black rook a4: rook a2 is pinned and cannot leave a-file.
    pos = position_from_rows(["....", "r...", "R...", "K..k"], turn=WHITE)
    moves = legal_moves(pos)
    assert sorted(moves) == ref_legal_moves(pos)
    rook_moves = [m for m in moves if m[0] == 4]
    assert rook_moves, "pinned rook may move along the pin line"
    for frm, to, promo in rook_moves:
        assert to % 4 == 0


def test_threefold_repetition_draw():
    game = new_game()
    # Use a sequence that repeats: Nc3? Find repetition quickly from initial position by replaying random reversible moves?
    # Simpler: build a game state directly with custom opening history and push moves.
    from tinychess.rules import GameState, position_key
    pos = position_from_rows(["k...", "....", "....", "K..R"], turn=WHITE)
    g = GameState(pos=pos, history=[position_key(pos)], moves=[])
    seq = ["d1d2", "a4b4", "d2d1", "b4a4"] * 2
    term = None
    for uci in seq:
        legal = g.legal_moves()
        move = parse_uci(uci)
        if move not in legal:
            # find mapping based on coordinates in tests
            raise AssertionError(f"{uci} not legal; legal={[move_to_uci(m) for m in legal]}")
        g.push(move)
        term = g.terminal()
        if term:
            break
    assert term is not None
    assert term.reason == "threefold"
    assert term.result == "1/2-1/2"


def test_fifty_move_rule():
    from tinychess.rules import GameState, position_key
    pos = position_from_rows(["k...", "....", "....", "KQ.."], turn=WHITE, halfmove=99)
    g = GameState(pos=pos, history=[position_key(pos)], moves=[])
    legal = g.legal_moves()
    # pick a non-pawn, non-capture move that does not stalemate the black king
    term = None
    for m in legal:
        if pos.board[m[1]] != 0 or abs(pos.board[m[0]]) == PAWN:
            continue
        g2 = GameState(pos=pos, history=[position_key(pos)], moves=[])
        g2.push(m)
        t = g2.terminal()
        if t is not None and t.reason == "fifty_move":
            term = t
            break
    assert term is not None and term.reason == "fifty_move"


def test_replay_validation_and_roundtrip():
    game = new_game()
    rng = random.Random(3)
    ucis = []
    for _ in range(25):
        moves = game.legal_moves()
        if not moves or game.terminal(moves):
            break
        m = rng.choice(moves)
        game.push(m)
        ucis.append(move_to_uci(m))
    final, term = replay(ucis)
    assert final.pos == game.pos
    assert len(final.moves) == len(ucis)
    with pytest.raises(ValueError):
        replay(["a1a4"])


def test_encoding_and_action_roundtrip():
    pos = initial_position()
    x = encode_position(pos, 1)
    assert x.shape == (15, 4, 4)
    assert x.dtype.name == "float32"
    assert x[:12].sum() == 16.0
    mask = legal_mask(legal_moves(pos))
    assert mask.shape == (ACTION_SIZE,)
    legal_idxs = [action_index(m) for m in legal_moves(pos)]
    assert mask.sum() == len(legal_idxs)
    for m in legal_moves(pos):
        assert index_to_action(action_index(m)) == m
        assert mask[action_index(m)]


def test_negamax_returns():
    # White captures (0.2), black captures (0.1), white checkmates (+1)
    r = [0.2, 0.1, 1.0]
    g = negamax_returns(r, gamma=1.0)
    assert g == [0.2 - (0.1 - 1.0), 0.1 - 1.0, 1.0]
    # checkmate on black's move => white to move return is negative
    r = [0.0, 1.0]
    g = negamax_returns(r, gamma=1.0)
    assert g == [-1.0, 1.0]


def test_reward_profiles_have_documented_weights():
    assert "classic" in PROFILES and "aggressive" in PROFILES and "positional" in PROFILES
    p = PROFILES["classic"]
    assert p.alpha_at(0, 1000) == p.alpha_start
    assert p.alpha_at(1000, 1000) == pytest.approx(p.alpha_end)
    assert p.alpha_at(5000, 1000) == pytest.approx(p.alpha_end)
