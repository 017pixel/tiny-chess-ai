"""Tiny Chess: 4x4 chess with K Q R N + 4 pawns and complete legal-move checking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

# Colors
WHITE = 0
BLACK = 1

# Piece types (0 = empty)
EMPTY = 0
PAWN = 1
KNIGHT = 2
ROOK = 3
QUEEN = 4
KING = 5
BISHOP = 6

# White pieces are positive, black pieces are negative.
PIECE_VALUES = {PAWN: 1, KNIGHT: 3, ROOK: 5, QUEEN: 9, BISHOP: 3, KING: 0}
MATERIAL_TOTAL = 21  # 4 pawns + knight + rook + queen
PROMO_TYPES = (QUEEN, ROOK, KNIGHT, BISHOP)
PROMO_CHARS = {QUEEN: "q", ROOK: "r", KNIGHT: "n", BISHOP: "b"}
CHAR_TO_PROMO = {v: k for k, v in PROMO_CHARS.items()}
PIECE_LETTERS = {PAWN: "P", KNIGHT: "N", ROOK: "R", QUEEN: "Q", KING: "K", BISHOP: "B"}
FILES = "abcd"
RANKS = "1234"

BOARD_SIZE = 4
NUM_SQUARES = 16
HALFMOVE_LIMIT = 100  # 50 full moves without pawn move or capture
MAX_PLIES = 200
REPETITION_LIMIT = 3

# Board layout: square = rank * 4 + file, rank 0 is White's back rank.
# Default start order: a1 N, b1 R, c1 Q, d1 K ("NRQK"), mirrored for Black.
# Why not RQKN? RQKN (a1 R, b1 Q, c1 K, d1 N) is mate in one for White (c2xd3#),
# which makes the game trivial. NRQK keeps the same pieces but is not solved in
# shallow search (see README and solver results).
# Black: a4 n, b4 r, c4 q, d4 k; pawns a3-d3.
START_BOARD: tuple[int, ...] = (
    KNIGHT, ROOK, QUEEN, KING,
    PAWN, PAWN, PAWN, PAWN,
    -PAWN, -PAWN, -PAWN, -PAWN,
    -KNIGHT, -ROOK, -QUEEN, -KING,
)

# Move = (from_sq, to_sq, promo_piece_type or 0)
Move = tuple[int, int, int]

KNIGHT_OFFSETS = ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2))
KING_OFFSETS = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))
ROOK_DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))
BISHOP_DIRS = ((1, 1), (1, -1), (-1, 1), (-1, -1))


@dataclass(frozen=True)
class Position:
    board: tuple[int, ...]
    turn: int
    halfmove: int = 0


def square_name(sq: int) -> str:
    return f"{FILES[sq % 4]}{sq // 4 + 1}"


def parse_square(name: str) -> int:
    if len(name) != 2 or name[0] not in FILES or name[1] not in RANKS:
        raise ValueError(f"invalid square: {name!r}")
    return (int(name[1]) - 1) * 4 + FILES.index(name[0])


def move_to_uci(move: Move) -> str:
    frm, to, promo = move
    return square_name(frm) + square_name(to) + (PROMO_CHARS[promo] if promo else "")


def parse_uci(text: str) -> Move:
    text = text.strip().lower()
    if len(text) not in (4, 5):
        raise ValueError(f"invalid move: {text!r}")
    frm = parse_square(text[:2])
    to = parse_square(text[2:4])
    promo = CHAR_TO_PROMO[text[4]] if len(text) == 5 else 0
    if promo not in (0, QUEEN, ROOK, KNIGHT, BISHOP):
        raise ValueError(f"invalid promotion: {text!r}")
    return (frm, to, promo)


def piece_owner(piece: int) -> Optional[int]:
    if piece > 0:
        return WHITE
    if piece < 0:
        return BLACK
    return None


def signed_piece(piece_type: int, color: int) -> int:
    return piece_type if color == WHITE else -piece_type


def initial_position() -> Position:
    return Position(START_BOARD, WHITE, 0)


def position_key(pos: Position) -> tuple:
    """Repetition key. Castling and en passant do not exist in Tiny Chess."""
    return (pos.board, pos.turn)


def is_attacked(board: tuple[int, ...] | list[int], sq: int, by_color: int) -> bool:
    """Return True if `sq` is attacked by any piece of `by_color`."""
    sign = 1 if by_color == WHITE else -1
    r, f = divmod(sq, 4)

    # Pawns: a white pawn on (r-1, f+-1) attacks (r, f); a black pawn on (r+1, f+-1).
    pr = r - 1 if by_color == WHITE else r + 1
    if 0 <= pr < 4:
        for df in (-1, 1):
            pf = f + df
            if 0 <= pf < 4 and board[pr * 4 + pf] == sign * PAWN:
                return True

    # Knights
    for df, dr in KNIGHT_OFFSETS:
        nf, nr = f + df, r + dr
        if 0 <= nf < 4 and 0 <= nr < 4 and board[nr * 4 + nf] == sign * KNIGHT:
            return True

    # King
    for df, dr in KING_OFFSETS:
        nf, nr = f + df, r + dr
        if 0 <= nf < 4 and 0 <= nr < 4 and board[nr * 4 + nf] == sign * KING:
            return True

    # Sliding pieces: rook/queen orthogonally, bishop/queen diagonally.
    for df, dr in ROOK_DIRS:
        nf, nr = f + df, r + dr
        while 0 <= nf < 4 and 0 <= nr < 4:
            p = board[nr * 4 + nf]
            if p:
                if p == sign * ROOK or p == sign * QUEEN:
                    return True
                break
            nf += df
            nr += dr
    for df, dr in BISHOP_DIRS:
        nf, nr = f + df, r + dr
        while 0 <= nf < 4 and 0 <= nr < 4:
            p = board[nr * 4 + nf]
            if p:
                if p == sign * BISHOP or p == sign * QUEEN:
                    return True
                break
            nf += df
            nr += dr
    return False


def find_king(board: tuple[int, ...] | list[int], color: int) -> int:
    target = KING if color == WHITE else -KING
    for sq, p in enumerate(board):
        if p == target:
            return sq
    return -1


def in_check(pos: Position, color: Optional[int] = None) -> bool:
    color = pos.turn if color is None else color
    king_sq = find_king(pos.board, color)
    if king_sq < 0:
        return False
    return is_attacked(pos.board, king_sq, 1 - color)


def _pseudo_moves(
    board: tuple[int, ...] | list[int],
    turn: int,
    king_sq: int,
) -> list[Move]:
    """All pseudo-legal moves for `turn` (may leave own king in check)."""
    sign = 1 if turn == WHITE else -1
    moves: list[Move] = []
    add = moves.append
    pawn_dir = 1 if turn == WHITE else -1
    promo_rank = 3 if turn == WHITE else 0
    start_rank = 1 if turn == WHITE else 2

    for sq, piece in enumerate(board):
        if piece == 0 or (piece > 0) != (turn == WHITE):
            continue
        ptype = abs(piece)
        r, f = divmod(sq, 4)

        if ptype == PAWN:
            nr = r + pawn_dir
            if 0 <= nr < 4:
                # forward (never a capture)
                if board[nr * 4 + f] == 0:
                    to = nr * 4 + f
                    if nr == promo_rank:
                        for promo in PROMO_TYPES:
                            add((sq, to, promo))
                    else:
                        add((sq, to, 0))
                # captures
                for df in (-1, 1):
                    nf = f + df
                    if 0 <= nf < 4:
                        to = nr * 4 + nf
                        target = board[to]
                        if target != 0 and (target > 0) != (turn == WHITE) and abs(target) != KING:
                            if nr == promo_rank:
                                for promo in PROMO_TYPES:
                                    add((sq, to, promo))
                            else:
                                add((sq, to, 0))

        elif ptype == KNIGHT:
            for df, dr in KNIGHT_OFFSETS:
                nf, nr = f + df, r + dr
                if 0 <= nf < 4 and 0 <= nr < 4:
                    target = board[nr * 4 + nf]
                    if target == 0 or ((target > 0) != (turn == WHITE) and abs(target) != KING):
                        add((sq, nr * 4 + nf, 0))

        elif ptype == KING:
            for df, dr in KING_OFFSETS:
                nf, nr = f + df, r + dr
                if 0 <= nf < 4 and 0 <= nr < 4:
                    target = board[nr * 4 + nf]
                    if target == 0 or ((target > 0) != (turn == WHITE) and abs(target) != KING):
                        add((sq, nr * 4 + nf, 0))

        else:
            if ptype == ROOK or ptype == QUEEN:
                for df, dr in ROOK_DIRS:
                    nf, nr = f + df, r + dr
                    while 0 <= nf < 4 and 0 <= nr < 4:
                        target = board[nr * 4 + nf]
                        if target == 0:
                            add((sq, nr * 4 + nf, 0))
                        else:
                            if (target > 0) != (turn == WHITE) and abs(target) != KING:
                                add((sq, nr * 4 + nf, 0))
                            break
                        nf += df
                        nr += dr
            if ptype == BISHOP or ptype == QUEEN:
                for df, dr in BISHOP_DIRS:
                    nf, nr = f + df, r + dr
                    while 0 <= nf < 4 and 0 <= nr < 4:
                        target = board[nr * 4 + nf]
                        if target == 0:
                            add((sq, nr * 4 + nf, 0))
                        else:
                            if (target > 0) != (turn == WHITE) and abs(target) != KING:
                                add((sq, nr * 4 + nf, 0))
                            break
                        nf += df
                        nr += dr

    return moves


def _apply_to_board(board: tuple[int, ...] | list[int], move: Move) -> tuple[list[int], int]:
    """Apply a move to a list copy. Returns (new_board, halfmove_reset_flag)."""
    frm, to, promo = move
    new_board = list(board)
    piece = new_board[frm]
    captured = new_board[to]
    new_board[frm] = 0
    if promo:
        new_board[to] = promo if piece > 0 else -promo
    else:
        new_board[to] = piece
    reset = (abs(piece) == PAWN) or (captured != 0)
    return new_board, 1 if reset else 0


def legal_moves(pos: Position) -> list[Move]:
    """All fully legal moves for the side to move."""
    board = pos.board
    turn = pos.turn
    own_king = find_king(board, turn)
    opp = 1 - turn
    moves: list[Move] = []
    for move in _pseudo_moves(board, turn, own_king):
        frm, to, promo = move
        new_board, _ = _apply_to_board(board, move)
        new_king = to if board[frm] == (KING if turn == WHITE else -KING) else own_king
        if new_king < 0:
            continue
        if not is_attacked(new_board, new_king, opp):
            moves.append(move)
    return moves


def apply_move(pos: Position, move: Move) -> Position:
    new_board, reset = _apply_to_board(pos.board, move)
    return Position(
        board=tuple(new_board),
        turn=1 - pos.turn,
        halfmove=0 if reset else pos.halfmove + 1,
    )


@dataclass
class Terminal:
    result: str        # "1-0", "0-1", "1/2-1/2"
    winner: Optional[int]  # WHITE, BLACK or None
    reason: str        # checkmate, stalemate, fifty_move, threefold, insufficient, ply_cap


@dataclass
class GameState:
    pos: Position
    history: list[tuple]
    moves: list[Move]

    def key(self) -> tuple:
        return position_key(self.pos)

    def repetition_count(self) -> int:
        k = self.key()
        return sum(1 for h in self.history if h == k)

    def push(self, move: Move) -> None:
        self.pos = apply_move(self.pos, move)
        self.moves.append(move)
        self.history.append(position_key(self.pos))

    def legal_moves(self) -> list[Move]:
        return legal_moves(self.pos)

    def terminal(self, moves: Optional[list[Move]] = None) -> Optional[Terminal]:
        """Terminal status of the current position (after the last move)."""
        if moves is None:
            moves = self.legal_moves()
        if not moves:
            if in_check(self.pos, self.pos.turn):
                winner = 1 - self.pos.turn
                return Terminal("1-0" if winner == WHITE else "0-1", winner, "checkmate")
            return Terminal("1/2-1/2", None, "stalemate")
        if self.pos.halfmove >= HALFMOVE_LIMIT:
            return Terminal("1/2-1/2", None, "fifty_move")
        if self.repetition_count() >= REPETITION_LIMIT:
            return Terminal("1/2-1/2", None, "threefold")
        if len(self.moves) >= MAX_PLIES:
            return Terminal("1/2-1/2", None, "ply_cap")
        # Insufficient material: only kings left
        non_kings = [p for p in self.pos.board if p != 0 and abs(p) != KING]
        if not non_kings:
            return Terminal("1/2-1/2", None, "insufficient")
        return None


def new_game() -> GameState:
    pos = initial_position()
    return GameState(pos=pos, history=[position_key(pos)], moves=[])


def replay(moves_uci: Iterable[str]) -> tuple[GameState, Optional[Terminal]]:
    """Replay a move list and validate every move. Raises ValueError on an illegal move."""
    state = new_game()
    for uci in moves_uci:
        move = parse_uci(uci) if isinstance(uci, str) else tuple(uci)
        legal = state.legal_moves()
        if move not in legal:
            raise ValueError(f"illegal move {move_to_uci(move)} at ply {len(state.moves) + 1}")
        state.push(move)
    return state, state.terminal()


def board_to_strings(board: tuple[int, ...]) -> list[str]:
    """16 entries in board order (rank 1 first), for the web frontend."""
    out = []
    for p in board:
        if p == 0:
            out.append("")
        else:
            letter = PIECE_LETTERS[abs(p)]
            out.append(letter if p > 0 else letter.lower())
    return out


def parse_board_row(row: str) -> list[int]:
    """Parse a 4-char row like 'RQKN' (White) or 'rqkn' (Black)."""
    out = []
    for ch in row:
        if ch == ".":
            out.append(0)
        else:
            t = next(k for k, v in PIECE_LETTERS.items() if v == ch.upper())
            out.append(t if ch.isupper() else -t)
    return out


def position_from_rows(rows_top_to_bottom: list[str], turn: int = WHITE, halfmove: int = 0) -> Position:
    """Build a Position from four rows given rank 4 down to rank 1."""
    board: list[int] = []
    for row in reversed(rows_top_to_bottom):
        board.extend(parse_board_row(row))
    return Position(tuple(board), turn, halfmove)


def perft(pos: Position, depth: int) -> int:
    """Count legal move sequences to a fixed depth."""
    if depth == 0:
        return 1
    moves = legal_moves(pos)
    if depth == 1:
        return len(moves)
    total = 0
    for m in moves:
        total += perft(apply_move(pos, m), depth - 1)
    return total


def check_status_after(pos: Position) -> bool:
    """True if the side to move is in check."""
    return in_check(pos, pos.turn)


__all__ = [
    "WHITE", "BLACK", "EMPTY", "PAWN", "KNIGHT", "ROOK", "QUEEN", "KING", "BISHOP",
    "PIECE_VALUES", "MATERIAL_TOTAL", "PROMO_TYPES", "START_BOARD", "Move",
    "Position", "Terminal", "GameState", "initial_position", "new_game", "legal_moves",
    "apply_move", "in_check", "is_attacked", "move_to_uci", "parse_uci", "replay",
    "square_name", "parse_square", "position_key", "board_to_strings",
    "position_from_rows", "perft", "check_status_after", "piece_owner",
]
