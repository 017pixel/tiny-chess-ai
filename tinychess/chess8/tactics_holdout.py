"""Known 64-position tactical diagnostic suite (8 categories).

Source: Lichess puzzle database (https://database.lichess.org/#puzzles),
Creative Commons CC0 1.0 Universal (public domain dedication).
Snapshot: December 2026, first 300,000 rows; selection was deterministic
by theme, rating 800-1800, popularity >= 85, >= 500 plays, and excludes
all development test, evaluation-opening and training-curriculum FENs.
Each FEN is the position *after* the opponent setup move, with the solver
to move.

Status after 2027-01-01: repeated evaluation has made this list a known
diagnostic set, not a blind final holdout.  It remains useful for direct
before/after diagnostics, but it must never be used for checkpoint selection
or tuning; the new frozen holdout is built separately under
``data/research/followup-20270101/artifacts/final_holdout.json``.
"""

from __future__ import annotations

HOLDOUT_SOURCE = "Lichess puzzle database (CC0 1.0), snapshot 2026-12, 64 positions"
HOLDOUT_CATEGORY_LABELS = {
    "mate_in_1": "Matt in 1",
    "mate_in_2": "Matt in 2",
    "fork": "Gabel",
    "pin": "Fesselung/Skewer",
    "hanging_piece": "Hängende Figur",
    "sacrifice": "Opfer/Ablenkung",
    "endgame": "Endspiel",
    "opening": "Eröffnung"
}

TACTICAL_HOLDOUT: list[dict] = [
  {
    "id": "lichess-001cr",
    "category": "mate_in_1",
    "fen": "8/3B2pp/p5k1/6P1/1ppp1K2/8/1P6/8 w - - 0 39",
    "solution_first_move": "d7e8",
    "rating": 1559,
    "themes": [
      "bishopEndgame",
      "endgame",
      "mate",
      "mateIn1",
      "oneMove"
    ],
    "puzzle_id": "001cr",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/7FFNwibw/black#76",
    "note": "Lichess-Rätsel 001cr, Rating 1559, Themen: bishopEndgame, endgame, mate, mateIn1, oneMove"
  },
  {
    "id": "lichess-002HE",
    "category": "mate_in_1",
    "fen": "1qr2rk1/1p1p1ppp/pB2p1n1/7n/2P1P3/1Q2NP1P/PP2BKPb/3R1R2 b - - 2 20",
    "solution_first_move": "b8g3",
    "rating": 1134,
    "themes": [
      "master",
      "mate",
      "mateIn1",
      "middlegame",
      "oneMove"
    ],
    "puzzle_id": "002HE",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/U21EXYdv#39",
    "note": "Lichess-Rätsel 002HE, Rating 1134, Themen: master, mate, mateIn1, middlegame, oneMove"
  },
  {
    "id": "lichess-002Q2",
    "category": "mate_in_1",
    "fen": "7k/p4R1p/3p3B/2pN1n2/2PbB1b1/3P2P1/P3r3/5R1K b - - 0 28",
    "solution_first_move": "f5g3",
    "rating": 868,
    "themes": [
      "cornerMate",
      "mate",
      "mateIn1",
      "middlegame",
      "oneMove"
    ],
    "puzzle_id": "002Q2",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/yqAJ1jMv#55",
    "note": "Lichess-Rätsel 002Q2, Rating 868, Themen: cornerMate, mate, mateIn1, middlegame, oneMove"
  },
  {
    "id": "lichess-003AX",
    "category": "mate_in_1",
    "fen": "2r2rk1/5ppp/bq2p3/p2pP1N1/Pb1p2P1/1P2P2P/2QN4/2R1K2R w K - 0 19",
    "solution_first_move": "c2h7",
    "rating": 1033,
    "themes": [
      "kingsideAttack",
      "mate",
      "mateIn1",
      "middlegame",
      "oneMove"
    ],
    "puzzle_id": "003AX",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/kRgejRSt/black#36",
    "note": "Lichess-Rätsel 003AX, Rating 1033, Themen: kingsideAttack, mate, mateIn1, middlegame, oneMove"
  },
  {
    "id": "lichess-003IX",
    "category": "mate_in_1",
    "fen": "8/3pk3/R7/1R2PK1p/2PPn1r1/8/8/8 b - - 0 43",
    "solution_first_move": "e4g3",
    "rating": 1706,
    "themes": [
      "endgame",
      "mate",
      "mateIn1",
      "oneMove"
    ],
    "puzzle_id": "003IX",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/576Btq56#85",
    "note": "Lichess-Rätsel 003IX, Rating 1706, Themen: endgame, mate, mateIn1, oneMove"
  },
  {
    "id": "lichess-004JD",
    "category": "mate_in_1",
    "fen": "3r4/R7/2p5/p1P2p2/1p4k1/nP2K3/P3NP2/8 b - - 4 41",
    "solution_first_move": "a3c2",
    "rating": 1306,
    "themes": [
      "cornerMate",
      "endgame",
      "mate",
      "mateIn1",
      "oneMove"
    ],
    "puzzle_id": "004JD",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/6vTeEc3x#81",
    "note": "Lichess-Rätsel 004JD, Rating 1306, Themen: cornerMate, endgame, mate, mateIn1, oneMove"
  },
  {
    "id": "lichess-0082f",
    "category": "mate_in_1",
    "fen": "r4rk1/2q2ppp/3pp3/4Pb1N/1p6/1p4Q1/PPP3PP/1K1RR3 w - - 0 22",
    "solution_first_move": "g3g7",
    "rating": 900,
    "themes": [
      "kingsideAttack",
      "mate",
      "mateIn1",
      "middlegame",
      "oneMove"
    ],
    "puzzle_id": "0082f",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/fHfmODEz/black#42",
    "note": "Lichess-Rätsel 0082f, Rating 900, Themen: kingsideAttack, mate, mateIn1, middlegame, oneMove"
  },
  {
    "id": "lichess-008rw",
    "category": "mate_in_1",
    "fen": "rn2kb1r/pp2pp1p/2p2np1/4q3/8/2N4Q/PPPPBPPP/R1B1K2R w KQkq - 0 9",
    "solution_first_move": "h3c8",
    "rating": 852,
    "themes": [
      "mate",
      "mateIn1",
      "oneMove",
      "opening"
    ],
    "puzzle_id": "008rw",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/t8GAyoIk/black#16",
    "note": "Lichess-Rätsel 008rw, Rating 852, Themen: mate, mateIn1, oneMove, opening"
  },
  {
    "id": "lichess-000Zo",
    "category": "mate_in_2",
    "fen": "4r3/1k6/pp3P2/1b5p/3R1p2/P1R2P2/1P4PP/6K1 b - - 0 35",
    "solution_first_move": "e8e1",
    "rating": 1350,
    "themes": [
      "endgame",
      "mate",
      "mateIn2",
      "operaMate",
      "short"
    ],
    "puzzle_id": "000Zo",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/n8Ff742v#69",
    "note": "Lichess-Rätsel 000Zo, Rating 1350, Themen: endgame, mate, mateIn2, operaMate, short"
  },
  {
    "id": "lichess-000hf",
    "category": "mate_in_2",
    "fen": "r1bq3r/pp1nbkp1/2p1p2p/8/2BP4/1PN3P1/P3QP1P/3R1RK1 w - - 0 20",
    "solution_first_move": "e2e6",
    "rating": 1386,
    "themes": [
      "mate",
      "mateIn2",
      "middlegame",
      "short"
    ],
    "puzzle_id": "000hf",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/71ygsFeE/black#38",
    "note": "Lichess-Rätsel 000hf, Rating 1386, Themen: mate, mateIn2, middlegame, short"
  },
  {
    "id": "lichess-005Bm",
    "category": "mate_in_2",
    "fen": "4rk2/p4q2/1p3Q1b/8/1p5N/2P1p3/P3P3/2K5 w - - 1 44",
    "solution_first_move": "h4g6",
    "rating": 1284,
    "themes": [
      "endgame",
      "mate",
      "mateIn2",
      "pin",
      "short"
    ],
    "puzzle_id": "005Bm",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/KKslCMev/black#86",
    "note": "Lichess-Rätsel 005Bm, Rating 1284, Themen: endgame, mate, mateIn2, pin, short"
  },
  {
    "id": "lichess-005nD",
    "category": "mate_in_2",
    "fen": "3rk2r/2qn2p1/p1Q1p3/3n3p/8/8/PP4PP/5R1K w k - 0 24",
    "solution_first_move": "c6e6",
    "rating": 1089,
    "themes": [
      "fork",
      "mate",
      "mateIn2",
      "middlegame",
      "short"
    ],
    "puzzle_id": "005nD",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/hlgaj6lV/black#46",
    "note": "Lichess-Rätsel 005nD, Rating 1089, Themen: fork, mate, mateIn2, middlegame, short"
  },
  {
    "id": "lichess-006HV",
    "category": "mate_in_2",
    "fen": "1r6/5k2/2Q1pNp1/p5Pp/1p2P2P/2P4R/KP3P2/3q4 b - - 0 31",
    "solution_first_move": "b4b3",
    "rating": 1132,
    "themes": [
      "endgame",
      "mate",
      "mateIn2",
      "short"
    ],
    "puzzle_id": "006HV",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/ibb2c72C#61",
    "note": "Lichess-Rätsel 006HV, Rating 1132, Themen: endgame, mate, mateIn2, short"
  },
  {
    "id": "lichess-006pe",
    "category": "mate_in_2",
    "fen": "r4r2/2q1Nb2/5Qpk/2n4p/pp5P/8/1PP2PP1/2KR3R w - - 0 29",
    "solution_first_move": "e7f5",
    "rating": 1612,
    "themes": [
      "master",
      "mate",
      "mateIn2",
      "middlegame",
      "pin",
      "short"
    ],
    "puzzle_id": "006pe",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/gkSEAS27/black#56",
    "note": "Lichess-Rätsel 006pe, Rating 1612, Themen: master, mate, mateIn2, middlegame, pin, short"
  },
  {
    "id": "lichess-007ku",
    "category": "mate_in_2",
    "fen": "r1bq3Q/1np3p1/p5k1/1p1Pp3/1Pn2BP1/2b2P2/P3K3/R4N2 w - - 0 36",
    "solution_first_move": "h8h5",
    "rating": 1681,
    "themes": [
      "mate",
      "mateIn2",
      "middlegame",
      "short"
    ],
    "puzzle_id": "007ku",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/QveLbBjG/black#70",
    "note": "Lichess-Rätsel 007ku, Rating 1681, Themen: mate, mateIn2, middlegame, short"
  },
  {
    "id": "lichess-009BH",
    "category": "mate_in_2",
    "fen": "3r3k/6p1/4Q3/4B3/1p3P2/4PKP1/3q4/8 w - - 18 52",
    "solution_first_move": "e6h6",
    "rating": 1400,
    "themes": [
      "endgame",
      "mate",
      "mateIn2",
      "pin",
      "short"
    ],
    "puzzle_id": "009BH",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/QauOOpOY/black#102",
    "note": "Lichess-Rätsel 009BH, Rating 1400, Themen: endgame, mate, mateIn2, pin, short"
  },
  {
    "id": "lichess-000Pw",
    "category": "fork",
    "fen": "6k1/5p1p/4p3/4q3/3n4/2Q3P1/PP1N1P1P/6K1 b - - 3 37",
    "solution_first_move": "d4e2",
    "rating": 1540,
    "themes": [
      "crushing",
      "endgame",
      "fork",
      "short"
    ],
    "puzzle_id": "000Pw",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/au2lCK5o#73",
    "note": "Lichess-Rätsel 000Pw, Rating 1540, Themen: crushing, endgame, fork, short"
  },
  {
    "id": "lichess-0017R",
    "category": "fork",
    "fen": "r2qk2r/pp2ppbp/1n1p2p1/3P4/2n5/2NBBP1P/PP3P2/R2QK2R w KQkq - 0 13",
    "solution_first_move": "d3c4",
    "rating": 1652,
    "themes": [
      "advantage",
      "fork",
      "long",
      "middlegame"
    ],
    "puzzle_id": "0017R",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/ol84k0z4/black#24",
    "note": "Lichess-Rätsel 0017R, Rating 1652, Themen: advantage, fork, long, middlegame"
  },
  {
    "id": "lichess-001wr",
    "category": "fork",
    "fen": "r4rk1/p3ppbp/Pp1q1np1/3PpbB1/2B5/2N2P2/1PPQ2PP/3RR1K1 b - - 0 18",
    "solution_first_move": "d6c5",
    "rating": 1033,
    "themes": [
      "advantage",
      "fork",
      "master",
      "masterVsMaster",
      "middlegame",
      "short"
    ],
    "puzzle_id": "001wr",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/KnJ2mojX#35",
    "note": "Lichess-Rätsel 001wr, Rating 1033, Themen: advantage, fork, master, masterVsMaster, middlegame, short"
  },
  {
    "id": "lichess-003jb",
    "category": "fork",
    "fen": "r3kb1r/p4ppp/b3p3/2pq4/3Q4/4BN2/PPP2PPP/R3K2R w KQkq - 0 12",
    "solution_first_move": "d4a4",
    "rating": 1067,
    "themes": [
      "crushing",
      "fork",
      "master",
      "middlegame",
      "short"
    ],
    "puzzle_id": "003jb",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/960EzUS0/black#22",
    "note": "Lichess-Rätsel 003jb, Rating 1067, Themen: crushing, fork, master, middlegame, short"
  },
  {
    "id": "lichess-003o0",
    "category": "fork",
    "fen": "r1bqk2r/pp1nbppp/3p4/1B1p4/3P1B2/5N2/PPP2PPP/R2QK2R b KQkq - 3 9",
    "solution_first_move": "d8a5",
    "rating": 1026,
    "themes": [
      "advantage",
      "fork",
      "master",
      "opening",
      "short"
    ],
    "puzzle_id": "003o0",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/Ae0t9V1Z#17",
    "note": "Lichess-Rätsel 003o0, Rating 1026, Themen: advantage, fork, master, opening, short"
  },
  {
    "id": "lichess-003r5",
    "category": "fork",
    "fen": "r2qr1k1/ppp2ppp/4P3/8/1nP2Q2/2N2N1P/PP3KP1/R4R2 b - - 0 15",
    "solution_first_move": "b4d3",
    "rating": 1068,
    "themes": [
      "crushing",
      "fork",
      "middlegame",
      "short"
    ],
    "puzzle_id": "003r5",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/JPN97v7j#29",
    "note": "Lichess-Rätsel 003r5, Rating 1068, Themen: crushing, fork, middlegame, short"
  },
  {
    "id": "lichess-0050w",
    "category": "fork",
    "fen": "5rk1/1p2p2p/p2p4/2pPb2R/2P1P3/1P1BKPrR/8/8 w - - 5 31",
    "solution_first_move": "h3g3",
    "rating": 1104,
    "themes": [
      "crushing",
      "endgame",
      "fork",
      "long"
    ],
    "puzzle_id": "0050w",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/QD8pUcTR/black#60",
    "note": "Lichess-Rätsel 0050w, Rating 1104, Themen: crushing, endgame, fork, long"
  },
  {
    "id": "lichess-005HG",
    "category": "fork",
    "fen": "r2q1rk1/p1p2pp1/3bbn1p/4N3/8/1P4P1/PBQPPP1P/RN2K2R b KQ - 2 12",
    "solution_first_move": "d6e5",
    "rating": 1778,
    "themes": [
      "advantage",
      "clearance",
      "fork",
      "long",
      "opening"
    ],
    "puzzle_id": "005HG",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/JTymzeq9#23",
    "note": "Lichess-Rätsel 005HG, Rating 1778, Themen: advantage, clearance, fork, long, opening"
  },
  {
    "id": "lichess-001xl",
    "category": "pin",
    "fen": "8/4R3/p4kpp/3B4/5q2/8/5P1P/6K1 w - - 6 41",
    "solution_first_move": "e7f7",
    "rating": 1163,
    "themes": [
      "advantage",
      "endgame",
      "master",
      "masterVsMaster",
      "short",
      "skewer",
      "superGM"
    ],
    "puzzle_id": "001xl",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/bEQkfPQD/black#80",
    "note": "Lichess-Rätsel 001xl, Rating 1163, Themen: advantage, endgame, master, masterVsMaster, short, skewer, superGM"
  },
  {
    "id": "lichess-0039T",
    "category": "pin",
    "fen": "1r5r/p3kp2/4p2p/4P3/R4Pp1/6P1/P1P4P/4K2R b K - 2 25",
    "solution_first_move": "b8b1",
    "rating": 1092,
    "themes": [
      "crushing",
      "defensiveMove",
      "endgame",
      "long",
      "rookEndgame",
      "skewer"
    ],
    "puzzle_id": "0039T",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/BrtVeJlj#49",
    "note": "Lichess-Rätsel 0039T, Rating 1092, Themen: crushing, defensiveMove, endgame, long, rookEndgame, skewer"
  },
  {
    "id": "lichess-003S3",
    "category": "pin",
    "fen": "1r3k1r/pNqnppb1/6pn/2p3Np/7P/2P2Q2/PP3PP1/R1B1K2R w KQ - 3 16",
    "solution_first_move": "g5e6",
    "rating": 1319,
    "themes": [
      "advantage",
      "middlegame",
      "pin",
      "short"
    ],
    "puzzle_id": "003S3",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/Eu6S0GPA/black#30",
    "note": "Lichess-Rätsel 003S3, Rating 1319, Themen: advantage, middlegame, pin, short"
  },
  {
    "id": "lichess-003eP",
    "category": "pin",
    "fen": "6k1/r1b1q3/2p3p1/2Pp4/1P2p1n1/2B1P3/NQ6/2K4R w - - 2 37",
    "solution_first_move": "h1h8",
    "rating": 1184,
    "themes": [
      "crushing",
      "exposedKing",
      "long",
      "middlegame",
      "skewer"
    ],
    "puzzle_id": "003eP",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/n9vCFmKh/black#72",
    "note": "Lichess-Rätsel 003eP, Rating 1184, Themen: crushing, exposedKing, long, middlegame, skewer"
  },
  {
    "id": "lichess-004mT",
    "category": "pin",
    "fen": "5Q2/8/1bk1p1p1/5p2/3p4/5qPK/7P/8 w - - 2 52",
    "solution_first_move": "f8a8",
    "rating": 1354,
    "themes": [
      "advantage",
      "endgame",
      "short",
      "skewer"
    ],
    "puzzle_id": "004mT",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/Jqhi4ozb/black#102",
    "note": "Lichess-Rätsel 004mT, Rating 1354, Themen: advantage, endgame, short, skewer"
  },
  {
    "id": "lichess-007tv",
    "category": "pin",
    "fen": "r3k1nr/1pp2ppp/1pnp4/4p1q1/2B1P3/3P1Q1P/PPP2PP1/R4RK1 w kq - 0 12",
    "solution_first_move": "f3f7",
    "rating": 1128,
    "themes": [
      "advantage",
      "attackingF2F7",
      "long",
      "middlegame",
      "skewer"
    ],
    "puzzle_id": "007tv",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/ky7qZNjk/black#22",
    "note": "Lichess-Rätsel 007tv, Rating 1128, Themen: advantage, attackingF2F7, long, middlegame, skewer"
  },
  {
    "id": "lichess-00AB1",
    "category": "pin",
    "fen": "8/7Q/3p1kp1/1p6/2b5/2q4P/5PPK/8 w - - 0 37",
    "solution_first_move": "h7h8",
    "rating": 1129,
    "themes": [
      "crushing",
      "endgame",
      "short",
      "skewer"
    ],
    "puzzle_id": "00AB1",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/KQDr21Ph/black#72",
    "note": "Lichess-Rätsel 00AB1, Rating 1129, Themen: crushing, endgame, short, skewer"
  },
  {
    "id": "lichess-00ICz",
    "category": "pin",
    "fen": "2k3r1/1p1q3p/1p2p3/1NbpQr2/P1p2P2/6P1/6KP/R4R2 w - - 1 32",
    "solution_first_move": "b5a7",
    "rating": 1181,
    "themes": [
      "crushing",
      "long",
      "middlegame",
      "skewer"
    ],
    "puzzle_id": "00ICz",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/aGEDdbh2/black#62",
    "note": "Lichess-Rätsel 00ICz, Rating 1181, Themen: crushing, long, middlegame, skewer"
  },
  {
    "id": "lichess-000lC",
    "category": "hanging_piece",
    "fen": "3r3r/pQNk1ppp/1qnR1n2/1B6/8/8/PPP3PP/5R1K b - - 0 19",
    "solution_first_move": "d7d6",
    "rating": 1304,
    "themes": [
      "advantage",
      "hangingPiece",
      "middlegame",
      "short"
    ],
    "puzzle_id": "000lC",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/vaqz2bx6#37",
    "note": "Lichess-Rätsel 000lC, Rating 1304, Themen: advantage, hangingPiece, middlegame, short"
  },
  {
    "id": "lichess-002bK",
    "category": "hanging_piece",
    "fen": "8/7p/4k3/pb1p1pPB/1n1P3P/N1p1P3/4K3/8 w - - 2 43",
    "solution_first_move": "a3b5",
    "rating": 1068,
    "themes": [
      "advantage",
      "endgame",
      "hangingPiece",
      "short"
    ],
    "puzzle_id": "002bK",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/IFGj8W5s/black#84",
    "note": "Lichess-Rätsel 002bK, Rating 1068, Themen: advantage, endgame, hangingPiece, short"
  },
  {
    "id": "lichess-00Cqg",
    "category": "hanging_piece",
    "fen": "3r2k1/pp4bp/4qpp1/3Pp3/8/4Q2P/4B1P1/2rR3K w - - 0 27",
    "solution_first_move": "d5e6",
    "rating": 1633,
    "themes": [
      "advantage",
      "defensiveMove",
      "hangingPiece",
      "long",
      "middlegame"
    ],
    "puzzle_id": "00Cqg",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/mXY3kzod/black#52",
    "note": "Lichess-Rätsel 00Cqg, Rating 1633, Themen: advantage, defensiveMove, hangingPiece, long, middlegame"
  },
  {
    "id": "lichess-00IF1",
    "category": "hanging_piece",
    "fen": "1k6/p1p5/P2p4/3P4/1PK2r1p/4P3/8/4B3 w - - 0 58",
    "solution_first_move": "e3f4",
    "rating": 1284,
    "themes": [
      "crushing",
      "defensiveMove",
      "endgame",
      "hangingPiece",
      "short"
    ],
    "puzzle_id": "00IF1",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/bX3dAdx9/black#114",
    "note": "Lichess-Rätsel 00IF1, Rating 1284, Themen: crushing, defensiveMove, endgame, hangingPiece, short"
  },
  {
    "id": "lichess-00InW",
    "category": "hanging_piece",
    "fen": "8/2p5/pp1p4/3P1N2/PPP1Pp2/5n1p/5K1k/8 w - - 0 47",
    "solution_first_move": "f2f3",
    "rating": 1455,
    "themes": [
      "crushing",
      "defensiveMove",
      "endgame",
      "hangingPiece",
      "knightEndgame",
      "long"
    ],
    "puzzle_id": "00InW",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/CZaimWSp/black#92",
    "note": "Lichess-Rätsel 00InW, Rating 1455, Themen: crushing, defensiveMove, endgame, hangingPiece, knightEndgame, long"
  },
  {
    "id": "lichess-00WzS",
    "category": "hanging_piece",
    "fen": "r2qk2r/2pn1p1n/pp1p2Bp/3Pp1b1/PPP1P3/2N1B3/3N2PP/R2Q1RK1 b kq - 0 17",
    "solution_first_move": "g5e3",
    "rating": 1451,
    "themes": [
      "advantage",
      "hangingPiece",
      "intermezzo",
      "middlegame",
      "short"
    ],
    "puzzle_id": "00WzS",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/pGUj7Dyu#33",
    "note": "Lichess-Rätsel 00WzS, Rating 1451, Themen: advantage, hangingPiece, intermezzo, middlegame, short"
  },
  {
    "id": "lichess-00hbV",
    "category": "hanging_piece",
    "fen": "8/pk1r2R1/1p2b3/8/2P2N2/1P6/1K6/8 w - - 22 61",
    "solution_first_move": "f4e6",
    "rating": 1043,
    "themes": [
      "crushing",
      "endgame",
      "hangingPiece",
      "master",
      "short"
    ],
    "puzzle_id": "00hbV",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/DL4VBFov/black#120",
    "note": "Lichess-Rätsel 00hbV, Rating 1043, Themen: crushing, endgame, hangingPiece, master, short"
  },
  {
    "id": "lichess-00hxr",
    "category": "hanging_piece",
    "fen": "r4rk1/pp3pBp/4p3/3p2qB/Q1p5/2PbP3/PP1N1P1P/R3K2R b KQ - 0 15",
    "solution_first_move": "g5h5",
    "rating": 1720,
    "themes": [
      "advantage",
      "hangingPiece",
      "long",
      "middlegame"
    ],
    "puzzle_id": "00hxr",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/4QIugid6#29",
    "note": "Lichess-Rätsel 00hxr, Rating 1720, Themen: advantage, hangingPiece, long, middlegame"
  },
  {
    "id": "lichess-001XA",
    "category": "sacrifice",
    "fen": "2r2rk1/pbq1bppp/8/8/2p1N3/P1Bn2P1/2Q2PBP/1R3RK1 w - - 4 24",
    "solution_first_move": "b1b7",
    "rating": 1774,
    "themes": [
      "crushing",
      "discoveredAttack",
      "long",
      "master",
      "middlegame",
      "sacrifice"
    ],
    "puzzle_id": "001XA",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/KZRiN695/black#46",
    "note": "Lichess-Rätsel 001XA, Rating 1774, Themen: crushing, discoveredAttack, long, master, middlegame, sacrifice"
  },
  {
    "id": "lichess-001h8",
    "category": "sacrifice",
    "fen": "2r3k1/2r4p/4p1p1/1p1q1pP1/p2P1P1Q/P6R/4bB2/2R3K1 w - - 6 35",
    "solution_first_move": "h4h7",
    "rating": 1683,
    "themes": [
      "crushing",
      "deflection",
      "kingsideAttack",
      "long",
      "middlegame",
      "sacrifice"
    ],
    "puzzle_id": "001h8",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/IxCahP6X/black#68",
    "note": "Lichess-Rätsel 001h8, Rating 1683, Themen: crushing, deflection, kingsideAttack, long, middlegame, sacrifice"
  },
  {
    "id": "lichess-004LZ",
    "category": "sacrifice",
    "fen": "8/7R/5p2/p7/7P/2p5/3k2N1/1K6 b - - 0 48",
    "solution_first_move": "c3c2",
    "rating": 1215,
    "themes": [
      "advancedPawn",
      "crushing",
      "defensiveMove",
      "deflection",
      "endgame",
      "long",
      "promotion"
    ],
    "puzzle_id": "004LZ",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/drahwNdj#95",
    "note": "Lichess-Rätsel 004LZ, Rating 1215, Themen: advancedPawn, crushing, defensiveMove, deflection, endgame, long, promotion"
  },
  {
    "id": "lichess-004Ud",
    "category": "sacrifice",
    "fen": "r1bqk2r/p3nppp/3p4/1pp5/4P3/4Q3/PPP2PPP/2KR1B1R w kq - 0 12",
    "solution_first_move": "f1b5",
    "rating": 1526,
    "themes": [
      "advantage",
      "interference",
      "long",
      "middlegame"
    ],
    "puzzle_id": "004Ud",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/pJ7nXTvE/black#22",
    "note": "Lichess-Rätsel 004Ud, Rating 1526, Themen: advantage, interference, long, middlegame"
  },
  {
    "id": "lichess-0068B",
    "category": "sacrifice",
    "fen": "r1q3k1/3nbppp/pp2p3/4B3/8/2N2Q2/PPPR1PPP/6K1 w - - 1 19",
    "solution_first_move": "d2d7",
    "rating": 1430,
    "themes": [
      "crushing",
      "deflection",
      "middlegame",
      "short"
    ],
    "puzzle_id": "0068B",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/LNdzAgWP/black#36",
    "note": "Lichess-Rätsel 0068B, Rating 1430, Themen: crushing, deflection, middlegame, short"
  },
  {
    "id": "lichess-006E1",
    "category": "sacrifice",
    "fen": "5rk1/R4pp1/1p5p/3Q4/1PPp2q1/3P2P1/5P2/4K3 b - - 0 34",
    "solution_first_move": "f8e8",
    "rating": 1509,
    "themes": [
      "crushing",
      "deflection",
      "endgame",
      "veryLong"
    ],
    "puzzle_id": "006E1",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/KaLKLKD5#67",
    "note": "Lichess-Rätsel 006E1, Rating 1509, Themen: crushing, deflection, endgame, veryLong"
  },
  {
    "id": "lichess-00DkJ",
    "category": "sacrifice",
    "fen": "3r1bnr/2p2ppp/2bk4/R7/5P2/2N5/4N1PP/1R4K1 w - - 4 22",
    "solution_first_move": "b1d1",
    "rating": 1480,
    "themes": [
      "crushing",
      "deflection",
      "exposedKing",
      "long",
      "middlegame"
    ],
    "puzzle_id": "00DkJ",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/JJiGlqDg/black#42",
    "note": "Lichess-Rätsel 00DkJ, Rating 1480, Themen: crushing, deflection, exposedKing, long, middlegame"
  },
  {
    "id": "lichess-00F6y",
    "category": "sacrifice",
    "fen": "2k3r1/pppb1prp/1q6/8/Q7/2P1R1P1/P4P1P/4R1K1 w - - 4 24",
    "solution_first_move": "e3e8",
    "rating": 937,
    "themes": [
      "long",
      "mate",
      "mateIn3",
      "middlegame",
      "queensideAttack",
      "sacrifice"
    ],
    "puzzle_id": "00F6y",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/Hii0fRVd/black#46",
    "note": "Lichess-Rätsel 00F6y, Rating 937, Themen: long, mate, mateIn3, middlegame, queensideAttack, sacrifice"
  },
  {
    "id": "lichess-0000D",
    "category": "endgame",
    "fen": "5rk1/1p3ppp/pq1Q1b2/8/8/1P3N2/P4PPP/3R2K1 b - - 3 27",
    "solution_first_move": "f8d8",
    "rating": 1460,
    "themes": [
      "advantage",
      "endgame",
      "short"
    ],
    "puzzle_id": "0000D",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/F8M8OS71#53",
    "note": "Lichess-Rätsel 0000D, Rating 1460, Themen: advantage, endgame, short"
  },
  {
    "id": "lichess-0008Q",
    "category": "endgame",
    "fen": "8/5R2/1p2P3/p4r2/P6p/1P3Pk1/4K3/8 b - - 2 64",
    "solution_first_move": "f5e5",
    "rating": 1393,
    "themes": [
      "advantage",
      "endgame",
      "rookEndgame",
      "short"
    ],
    "puzzle_id": "0008Q",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/MQSyb3KW#127",
    "note": "Lichess-Rätsel 0008Q, Rating 1393, Themen: advantage, endgame, rookEndgame, short"
  },
  {
    "id": "lichess-000Sa",
    "category": "endgame",
    "fen": "2Q2bk1/5p1p/p5p1/2p3P1/4B3/7P/qPr2P2/2K4R w - - 0 33",
    "solution_first_move": "e4c2",
    "rating": 1563,
    "themes": [
      "advantage",
      "endgame",
      "short"
    ],
    "puzzle_id": "000Sa",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/lTTa9lwd/black#64",
    "note": "Lichess-Rätsel 000Sa, Rating 1563, Themen: advantage, endgame, short"
  },
  {
    "id": "lichess-001wR",
    "category": "endgame",
    "fen": "6nr/p4p1p/k1p5/1p6/1QN5/2P1P3/4KPqP/8 w - - 0 27",
    "solution_first_move": "b4a5",
    "rating": 1163,
    "themes": [
      "endgame",
      "long",
      "mate",
      "mateIn3"
    ],
    "puzzle_id": "001wR",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/ruvbd9JW/black#52",
    "note": "Lichess-Rätsel 001wR, Rating 1163, Themen: endgame, long, mate, mateIn3"
  },
  {
    "id": "lichess-002Uy",
    "category": "endgame",
    "fen": "8/8/1p6/k7/P7/1KR4r/8/8 b - - 27 64",
    "solution_first_move": "h3c3",
    "rating": 1666,
    "themes": [
      "crushing",
      "defensiveMove",
      "endgame",
      "long",
      "rookEndgame"
    ],
    "puzzle_id": "002Uy",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/sLU7YN1A#127",
    "note": "Lichess-Rätsel 002Uy, Rating 1666, Themen: crushing, defensiveMove, endgame, long, rookEndgame"
  },
  {
    "id": "lichess-003UW",
    "category": "endgame",
    "fen": "8/6pk/7p/2pq4/3p4/5PP1/P3QK1P/8 w - - 2 41",
    "solution_first_move": "e2e4",
    "rating": 1519,
    "themes": [
      "advantage",
      "endgame",
      "queenEndgame",
      "short"
    ],
    "puzzle_id": "003UW",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/cXMga3rb/black#80",
    "note": "Lichess-Rätsel 003UW, Rating 1519, Themen: advantage, endgame, queenEndgame, short"
  },
  {
    "id": "lichess-0040n",
    "category": "endgame",
    "fen": "r7/p2k1pp1/p1p1pn2/3p4/3P4/P3PQp1/1PP2P1R/2K5 b - - 0 20",
    "solution_first_move": "g3h2",
    "rating": 1331,
    "themes": [
      "advancedPawn",
      "advantage",
      "endgame",
      "short"
    ],
    "puzzle_id": "0040n",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/WIUWcrdG#39",
    "note": "Lichess-Rätsel 0040n, Rating 1331, Themen: advancedPawn, advantage, endgame, short"
  },
  {
    "id": "lichess-0048h",
    "category": "endgame",
    "fen": "4r3/p5k1/2R4p/2Pp4/1P1pr1P1/P6P/8/3R3K b - - 0 35",
    "solution_first_move": "e4e1",
    "rating": 1175,
    "themes": [
      "crushing",
      "endgame",
      "exposedKing",
      "long",
      "rookEndgame"
    ],
    "puzzle_id": "0048h",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/dq15P00L#69",
    "note": "Lichess-Rätsel 0048h, Rating 1175, Themen: crushing, endgame, exposedKing, long, rookEndgame"
  },
  {
    "id": "lichess-009FP",
    "category": "opening",
    "fen": "r1b1k1nr/ppp2pbp/3p1qp1/4p3/2BnP3/N2P2QP/PPP2PP1/R1B1K2R w KQkq - 0 10",
    "solution_first_move": "c1g5",
    "rating": 1313,
    "themes": [
      "advantage",
      "opening",
      "short",
      "trappedPiece"
    ],
    "puzzle_id": "009FP",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/2ndCtdd9/black#18",
    "note": "Lichess-Rätsel 009FP, Rating 1313, Themen: advantage, opening, short, trappedPiece"
  },
  {
    "id": "lichess-009Sz",
    "category": "opening",
    "fen": "r2qkb1r/pp4pp/4ppb1/3pN2B/3nnP2/2N5/PPP3PP/R1B1QRK1 w kq - 2 12",
    "solution_first_move": "e5g6",
    "rating": 1725,
    "themes": [
      "advantage",
      "opening",
      "short"
    ],
    "puzzle_id": "009Sz",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/FrC1DVlf/black#22",
    "note": "Lichess-Rätsel 009Sz, Rating 1725, Themen: advantage, opening, short"
  },
  {
    "id": "lichess-00Bul",
    "category": "opening",
    "fen": "rnbqk2r/pp3ppp/5n2/4N3/2p5/2P5/P1PPQPPP/R1B1K2R w KQkq - 0 9",
    "solution_first_move": "e5c6",
    "rating": 1191,
    "themes": [
      "advantage",
      "discoveredAttack",
      "discoveredCheck",
      "opening",
      "short"
    ],
    "puzzle_id": "00Bul",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/70pObIpq/black#16",
    "note": "Lichess-Rätsel 00Bul, Rating 1191, Themen: advantage, discoveredAttack, discoveredCheck, opening, short"
  },
  {
    "id": "lichess-00Htd",
    "category": "opening",
    "fen": "rnbqk2r/1p3ppp/p4b2/2PQ4/8/2N2N2/PP2PPPP/R3KB1R b KQkq - 0 9",
    "solution_first_move": "f6c3",
    "rating": 943,
    "themes": [
      "crushing",
      "intermezzo",
      "opening",
      "short"
    ],
    "puzzle_id": "00Htd",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/ZWQwqa9S#17",
    "note": "Lichess-Rätsel 00Htd, Rating 943, Themen: crushing, intermezzo, opening, short"
  },
  {
    "id": "lichess-00JYV",
    "category": "opening",
    "fen": "r2q1rk1/p1p1bppp/2pp2b1/4p3/4n1PN/2NP3P/PPP2PK1/R1BQ1R2 w - - 0 12",
    "solution_first_move": "h4g6",
    "rating": 1648,
    "themes": [
      "advantage",
      "kingsideAttack",
      "long",
      "opening"
    ],
    "puzzle_id": "00JYV",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/rJrzfvfs/black#22",
    "note": "Lichess-Rätsel 00JYV, Rating 1648, Themen: advantage, kingsideAttack, long, opening"
  },
  {
    "id": "lichess-00R0l",
    "category": "opening",
    "fen": "rnbqkb1r/pp3p1p/6pn/P1ppp3/8/3P1P2/1PP1P1P1/RNBQKBNR w KQkq - 0 8",
    "solution_first_move": "c1h6",
    "rating": 1254,
    "themes": [
      "advantage",
      "opening",
      "short"
    ],
    "puzzle_id": "00R0l",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/y06s0jL8/black#14",
    "note": "Lichess-Rätsel 00R0l, Rating 1254, Themen: advantage, opening, short"
  },
  {
    "id": "lichess-00SyL",
    "category": "opening",
    "fen": "1rb2rk1/4bppp/p1n1p3/1pq1P3/7N/P5P1/1PQ2PBP/R1B2RK1 w - - 2 16",
    "solution_first_move": "c2c5",
    "rating": 1182,
    "themes": [
      "capturingDefender",
      "crushing",
      "opening",
      "short"
    ],
    "puzzle_id": "00SyL",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/f988q4eE/black#30",
    "note": "Lichess-Rätsel 00SyL, Rating 1182, Themen: capturingDefender, crushing, opening, short"
  },
  {
    "id": "lichess-00d1o",
    "category": "opening",
    "fen": "r2qk1nr/pbpp1pbp/1p2p1p1/3Pn1B1/2P1P3/3B1N2/PP3PPP/RN1Q1RK1 b kq - 1 8",
    "solution_first_move": "e5f3",
    "rating": 996,
    "themes": [
      "crushing",
      "kingsideAttack",
      "opening",
      "short"
    ],
    "puzzle_id": "00d1o",
    "source": "lichess_db_puzzle.csv.zst (CC0 1.0), snapshot 2026-12",
    "game_url": "https://lichess.org/game/Twrqm0Jp#15",
    "note": "Lichess-Rätsel 00d1o, Rating 996, Themen: crushing, kingsideAttack, opening, short"
  }
]

__all__ = ["HOLDOUT_SOURCE", "HOLDOUT_CATEGORY_LABELS", "TACTICAL_HOLDOUT"]
