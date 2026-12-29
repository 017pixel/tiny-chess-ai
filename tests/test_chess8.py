"""8x8 standard chess rules, encoding, network, training and web API tests."""

from __future__ import annotations

import random
import time

import chess
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from tinychess.chess8.agents import GreedyAgent, MinimaxAgent, RandomAgent
from tinychess.chess8.encoding import (
    ACTION_SIZE, STATE_CHANNELS, action_index, encode_board, index_to_action,
    legal_mask,
)
from tinychess.chess8.network import ChessNet, load_checkpoint, save_checkpoint
from tinychess.chess8.rules import (
    BLACK, WHITE, board_to_strings, replay, terminal_for,
)
from tinychess.chess8.selfplay import AgentSlot, ChessEnv, MatchRunner, NetPolicy, apply_move_to_env
from tinychess.chess8.trainer import ChessTrainer
from tinychess.config import TrainConfig
from tinychess.storage import Database
from tinychess.web.app import create_app


def test_chess8_encoding_roundtrip_and_mask():
    board = chess.Board()
    x = encode_board(board)
    assert x.shape == (STATE_CHANNELS, 8, 8)
    assert x[:12].sum() == 32
    moves = list(board.legal_moves)
    mask = legal_mask(moves)
    assert mask.shape == (ACTION_SIZE,)
    assert int(mask.sum()) == len(moves) == 20
    for move in moves:
        idx = action_index(move)
        assert 0 <= idx < ACTION_SIZE
        assert mask[idx]
        assert index_to_action(idx) == move
    # Castling rights and side-to-move planes change after moves.
    board.push_uci("e2e4")
    x2 = encode_board(board)
    assert x2[17].all()
    assert x[:12].sum() == 32


def test_chess8_full_rules_castling_en_passant_promotion_and_draws():
    # Castling: White may castle kingside after clearing f1/g1.
    board, term = replay(["e2e4", "a7a6", "e4e5", "d7d5", "e5d6", "c7d6",
                          "g1f3", "b8c6", "f1e2", "c8f5", "e1g1"])
    assert term is None
    assert board.piece_at(chess.G1).piece_type == chess.KING
    assert board.piece_at(chess.F1).piece_type == chess.ROOK
    # En passant capture was played at move 5 (e5xd6).
    assert board.piece_at(chess.D6).piece_type == chess.PAWN
    assert board.piece_at(chess.D5) is None

    # Promotion offers queen, rook, bishop and knight.
    b = chess.Board("8/P7/8/8/8/8/8/k6K w - - 0 1")
    promos = sorted(m.uci() for m in b.legal_moves if m.promotion)
    assert promos == ["a7a8b", "a7a8n", "a7a8q", "a7a8r"]
    b.push(chess.Move.from_uci("a7a8q"))
    assert b.piece_at(chess.A8).piece_type == chess.QUEEN
    # Underpromotion keeps the chosen piece.
    b2 = chess.Board("8/P7/8/8/8/8/8/k6K w - - 0 1")
    b2.push(chess.Move.from_uci("a7a8n"))
    assert b2.piece_at(chess.A8).piece_type == chess.KNIGHT

    # Checkmate, stalemate and insufficient material.
    _, mate = replay(["f2f3", "e7e5", "g2g4", "d8h4"])
    assert mate is not None and mate.reason == "checkmate" and mate.winner == BLACK
    stale_board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    assert not list(stale_board.legal_moves) and not stale_board.is_check()
    assert terminal_for(stale_board).reason == "stalemate"
    bare = chess.Board("8/8/8/4k3/8/8/8/4K3 w - - 0 1")
    assert terminal_for(bare).reason == "insufficient"
    # Threefold repetition and fifty-move rule.
    rep_board, rep_term = replay(["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"])
    assert rep_term is not None and rep_term.reason in ("threefold", "fifty_move")
    # Training ply cap only applies when configured.
    capped, cap_term = replay(["e2e4", "e7e5"], max_plies=2)
    assert cap_term is not None and cap_term.reason == "ply_cap"
    assert terminal_for(capped) is None


def test_chess8_agents_and_network_roundtrip(tmp_path):
    rng = random.Random(0)
    board = chess.Board()
    for agent in (RandomAgent(), GreedyAgent(), MinimaxAgent(2)):
        move = agent.choose(board, rng)
        assert move in board.legal_moves
    # Greedy takes a free queen.
    b = chess.Board("k7/8/8/8/8/3q4/4P3/7K w - - 0 1")
    move = GreedyAgent().choose(b, rng)
    assert move.uci() == "e2d3"

    model = ChessNet(channels=8, blocks=1)
    x = torch.from_numpy(encode_board(board)).unsqueeze(0)
    logits, value = model(x)
    assert logits.shape == (1, ACTION_SIZE) and value.shape == (1,)
    path = tmp_path / "chess.pt"
    save_checkpoint(path, model, {"tag": "test"})
    loaded, extra = load_checkpoint(path, "cpu")
    assert extra["tag"] == "test" and loaded.channels == 8 and loaded.blocks == 1
    with torch.inference_mode():
        logits2, _ = loaded(x)
    assert torch.allclose(logits, logits2)


def test_chess8_selfplay_reward_environment():
    from tinychess.rewards import get_profile
    profile = get_profile("chess_aggressive")
    slot = AgentSlot(kind="learner", label="learner", policy_id="learner")
    env = ChessEnv(game_id=1, white=slot, black=slot, alpha=0.45, profile=profile, max_plies=0)
    # 1. e4 is encoded as a policy action.
    board = env.board
    move = chess.Move.from_uci("e2e4")
    assert move in env.legal
    idx = action_index(move)
    assert env.mask[idx]
    done = apply_move_to_env(env, move, profile, 1.0, "run", 1, "cp")
    assert not done and env.board.fen().startswith("rnbqkbnr/pppppppp/8/8/4P3")
    # Fool's mate: the final move gets the win reward.
    env2 = ChessEnv(game_id=2, white=slot, black=slot, alpha=0.0, profile=profile, max_plies=0)
    for uci in ("f2f3", "e7e5", "g2g4"):
        mv = chess.Move.from_uci(uci)
        assert not apply_move_to_env(env2, mv, profile, 1.0, "run", 1, "cp")
    done = apply_move_to_env(env2, chess.Move.from_uci("d8h4"), profile, 1.0, "run", 1, "cp")
    assert done and env2.record["result"] == "0-1" and env2.record["termination"] == "checkmate"
    assert env2.record["reward_white"] < 0 < env2.record["reward_black"]
    assert env2.record["reward_white"] == pytest.approx(-env2.record["reward_black"])


@pytest.fixture(scope="module")
def chess_smoke_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("chess8_run")
    cfg = TrainConfig(
        run_name="Schach Test", game_type="chess", reward_profile="chess_aggressive",
        seed=5, device="cpu", data_dir=str(tmp), parallel_games=2, games_per_iter=2,
        max_iterations=1, max_plies=16, ppo_epochs=1, minibatch_size=16, channels=8,
        blocks=1, eval_every_iters=1, eval_games_random=2, eval_games_greedy=2,
        eval_games_minimax2=2, eval_games_minimax4=2, eval_minimax_interval=1,
        eval_best_min_games=8, checkpoint_every_iters=1, backup_every_hours=24.0,
    )
    trainer = ChessTrainer(cfg, run_id="chess-smoke", fresh=True)
    trainer.run()
    return tmp, cfg


def test_chess8_training_smoke_persists_data(chess_smoke_run):
    tmp, _ = chess_smoke_run
    db = Database(tmp / "tinychess.sqlite3")
    run = db.get_run("chess-smoke")
    assert run is not None and run["status"] == "stopped"
    assert run["config"]["game_type"] == "chess"
    metrics = db.get_metrics("chess-smoke")
    assert len(metrics) == 1 and metrics[0]["games_total"] == 2
    cps = db.get_checkpoints("chess-smoke")
    assert len(cps) >= 2 and cps[0]["kind"] == "initial"
    games, total = db.get_games("chess-smoke", limit=10)
    assert total == 2
    for game in games:
        full = db.get_game(game["id"])
        _, term = replay(full["moves"].split(), max_plies=16)
        assert term is not None and term.result == game["result"]
        assert game["reward_white"] == pytest.approx(-game["reward_black"])
    evals = db.get_latest_evals("chess-smoke")
    assert {e["opponent"] for e in evals} == {"random", "greedy", "minimax_d2", "minimax_d3"}
    best = db.best_checkpoint("chess-smoke")
    assert best is not None and best["metrics"].get("eval_composite") is not None


def test_chess8_web_live_play_and_models(chess_smoke_run, monkeypatch):
    tmp, _ = chess_smoke_run
    app = create_app(tmp)
    client = TestClient(app)

    live = client.get("/api/live").json()
    assert live["run"]["id"] == "chess-smoke" and live["game_type"] == "chess"
    assert live["run"]["game_type"] == "chess"
    assert [a["id"] for a in live["anchors"]] == ["random", "greedy", "minimax_d2", "minimax_d3"]
    assert live["latest_checkpoint"] is not None
    assert live["solver"] is None
    assert live["reward_profile"]["name"] == "chess_aggressive"

    games = client.get("/api/runs/chess-smoke/games?limit=2").json()
    assert games["total"] == 2
    detail = client.get(f"/api/games/{games['games'][0]['id']}").json()
    assert detail["game"]["game_type"] == "chess"
    assert len(detail["states"][0]["board"]) == 64
    assert len(detail["moves"]) == detail["game"]["plies"]
    assert detail["states"][0]["board"][:8] == ["R", "N", "B", "Q", "K", "B", "N", "R"]

    cp = live["latest_checkpoint"]["id"]
    r = client.post("/api/play/new", json={
        "run_id": "chess-smoke", "checkpoint_id": cp, "human_color": 0, "style": "best",
    })
    assert r.status_code == 200
    s = r.json()
    assert s["game_type"] == "chess" and s["status"] == "your_turn"
    assert len(s["board"]) == 64 and len(s["legal_moves"]) == 20
    e2e4 = next(m for m in s["legal_moves"] if m["uci"] == "e2e4")
    assert e2e4["from"] == chess.E2 and e2e4["to"] == chess.E4
    r = client.post("/api/play/move", json={"session_id": s["session_id"], "uci": "e2e4"})
    assert r.status_code == 200
    s2 = r.json()
    assert s2["moves"][0]["uci"] == "e2e4" and s2["moves"][0]["notation"] == "e4"
    assert s2["ply_count"] >= 1
    if s2["status"] == "your_turn":
        assert s2["moves"][-1]["by"] == "ai" and s2["ply_count"] == 2
    bad = client.post("/api/play/move", json={"session_id": s["session_id"], "uci": "e2e5"})
    assert bad.status_code in (400, 409)
    undo = client.post("/api/play/undo", json={"session_id": s["session_id"]})
    assert undo.status_code == 200 and undo.json()["ply_count"] == 0

    r = client.post("/api/play/new", json={
        "run_id": "chess-smoke", "checkpoint_id": cp, "human_color": 1, "style": "varied",
    })
    assert r.status_code == 200
    sb = r.json()
    assert sb["status"] == "your_turn" and sb["ply_count"] == 1 and sb["moves"][0]["by"] == "ai"
    assert sum(1 for sq in sb["board"] if sq) == 32 and len(sb["legal_moves"]) == 20

    models = client.get("/api/models").json()
    entry = next(m for m in models["models"] if m["id"] == "chess-smoke")
    assert entry["game_type"] == "chess" and entry["status"] == "stopped"

    # Service actions are mocked so the test never touches systemd.
    calls = []
    monkeypatch.setattr("tinychess.services.start_service", lambda rid: calls.append(("start", rid)) or {"active": True})
    monkeypatch.setattr("tinychess.services.stop_service", lambda rid: calls.append(("stop", rid)) or {"active": False})
    started = client.post("/api/runs/chess-smoke/start")
    assert started.status_code == 200 and started.json()["ok"] is True
    assert calls[-1] == ("start", "chess-smoke")
    stopped = client.post("/api/runs/chess-smoke/stop")
    assert stopped.status_code == 200 and stopped.json()["ok"] is True
    assert calls[-1] == ("stop", "chess-smoke")
    assert client.get("/api/live").json()["run"]["status"] == "stopped"


def test_chess8_strategic_reward_profile_penalises_hanging_queen():
    import math

    from tinychess.chess8.rewards import (
        component_names, reward_from_features, strategic_features,
    )
    from tinychess.chess8.rules import captured_piece_type
    from tinychess.rewards import get_profile

    profile = get_profile("chess_strategic")
    names = component_names(profile)
    for key in ("material", "placement", "king_safety", "mobility",
                "development", "pawn_structure", "hanging", "tactics"):
        assert key in names

    # Qxd5?? hangs the queen to the c6 pawn: the bounded shaping reward must
    # be clearly negative even though a pawn was captured.
    board = chess.Board("4k3/8/2p5/3p4/8/8/3Q4/4K3 w - - 0 1")
    before = board.copy(stack=False)
    move = chess.Move.from_uci("d2d5")
    captured = captured_piece_type(board, move)
    board.push(move)
    feats = strategic_features(before, move, board, captured, board.is_check(), False)
    reward, scaled, _ = reward_from_features(profile, feats, 0.3)
    assert feats["hanging"] < 0
    assert reward < 0
    assert scaled["hanging"] < 0
    assert math.isfinite(reward)

    # A complete game with the strategic profile stays zero-sum and records
    # all strategic components in its breakdown.
    slot = AgentSlot(kind="learner", label="learner", policy_id="learner")
    env = ChessEnv(game_id=3, white=slot, black=slot, alpha=0.3, profile=profile, max_plies=0)
    for uci in ("f2f3", "e7e5", "g2g4", "d8h4"):
        done = apply_move_to_env(env, chess.Move.from_uci(uci), profile, 1.0, "run", 1, "cp")
    assert done and env.record is not None
    rec = env.record
    assert rec["result"] == "0-1" and rec["reward_white"] == pytest.approx(-rec["reward_black"])
    net = rec["reward_breakdown"]["net"]
    for key in ("material", "placement", "hanging", "tactics", "outcome"):
        assert key in net
        assert math.isfinite(net[key])


def test_chess8_benchmark_suite_is_valid_and_has_required_categories():
    from tinychess.chess8.benchmark import CATEGORY_LABELS, TACTICAL_SUITE

    assert len(TACTICAL_SUITE) >= 14
    assert {"queen_for_pawn", "pin", "fork", "mate_threat", "opening",
            "middlegame", "endgame"} <= set(CATEGORY_LABELS)
    seen_ids = set()
    for pos in TACTICAL_SUITE:
        assert pos["id"] not in seen_ids
        seen_ids.add(pos["id"])
        board = chess.Board(pos["fen"])
        assert board.is_valid()
        legal = {m.uci() for m in board.legal_moves}
        assert legal
        for trap in pos.get("trap_moves", []):
            assert trap in legal
        for best in pos.get("expected_best_any", []):
            assert best in legal


def test_chess8_web_exposes_human_feedback_contract(chess_smoke_run):
    tmp, _ = chess_smoke_run
    client = TestClient(create_app(tmp))
    live = client.get("/api/live").json()
    assert live["human_feedback"]["games_total"] == 0
    assert live["human_feedback"]["updates_total"] == 0
    assert isinstance(live["stockfish"], bool)
    assert len(live["latest_metric"]["reward_components"]) >= 2
    resp = client.get("/api/human-games")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 0 and body["summary"]["positions_total"] == 0
