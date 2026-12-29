"""Standard 8x8 chess variant built on python-chess."""

from __future__ import annotations

from .encoding import (
    ACTION_SIZE, STATE_CHANNELS, action_index, encode_board, index_to_action,
    legal_mask, repetition_flag,
)
from .rules import (
    BLACK, WHITE, Terminal, board_to_strings, initial_board, new_board,
    parse_uci, replay, square_name, terminal_for,
)

__all__ = [
    "ACTION_SIZE", "STATE_CHANNELS", "action_index", "encode_board", "index_to_action",
    "legal_mask", "repetition_flag", "BLACK", "WHITE", "Terminal", "board_to_strings",
    "initial_board", "new_board", "parse_uci", "replay", "square_name", "terminal_for",
]
