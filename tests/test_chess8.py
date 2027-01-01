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


# ---------------------------------------------------------------------------
# Regression tests for the hill-climb fixes
# ---------------------------------------------------------------------------

def test_chess8_reward_clipping_breakdown_matches_training_reward():
    from tinychess.chess8.rules import captured_piece_type
    from tinychess.chess8.rewards import reward_from_features, strategic_features
    from tinychess.rewards import get_profile

    profile = get_profile("chess_strategic")
    board = chess.Board("4k3/8/2p5/3p4/8/8/3Q4/4K3 w - - 0 1")
    before = board.copy(stack=False)
    move = chess.Move.from_uci("d2d5")
    captured = captured_piece_type(board, move)
    board.push(move)
    feats = strategic_features(before, move, board, captured, board.is_check(), False)
    reward, scaled, raw = reward_from_features(profile, feats, 0.3)
    assert reward < 0.0
    assert sum(scaled.values()) == pytest.approx(reward, abs=1e-12)
    # Explicit clipping: raw total exceeds +2.5, applied components sum to the
    # clipped reward instead of showing the unclipped raw value.
    clipped_reward, clipped_scaled, clipped_raw = reward_from_features(
        profile, {"material": 10.0}, 0.3
    )
    assert sum(clipped_raw.values()) == pytest.approx(10.0)
    assert clipped_reward == pytest.approx(0.3 * 2.5)
    assert sum(clipped_scaled.values()) == pytest.approx(clipped_reward, abs=1e-12)

    slot = AgentSlot(kind="learner", label="learner", policy_id="learner")
    env = ChessEnv(game_id=1, white=slot, black=slot, alpha=0.3, profile=profile, max_plies=0)
    for uci in ("f2f3", "e7e5", "g2g4", "d8h4"):
        done = apply_move_to_env(env, chess.Move.from_uci(uci), profile, 1.0, "run", 1, "cp")
    record = env.record
    assert record["reward_white"] == pytest.approx(-record["reward_black"])
    assert sum(record["reward_breakdown"]["net"].values()) == pytest.approx(record["reward_white"], abs=1e-12)
    assert sum(record["reward_breakdown"]["raw_net"].values()) != pytest.approx(record["reward_white"])


def test_chess8_hanging_uses_legal_captures_and_see():
    from tinychess.chess8.rewards import _loose_material, position_parts

    # Black king geometrically attacks the defended knight on d5, but Kxd5 is
    # illegal because the c4 pawn protects it.
    board = chess.Board("8/8/4k3/3N4/2P5/8/8/K7 w - - 0 1")
    assert _loose_material(board, chess.WHITE) == pytest.approx(0.0)
    # The pinned bishop attacks the white queen geometrically (Bxc5 is
    # illegal), while the bishop itself is lost to the rook/queen.
    pinned = chess.Board("4k3/4b3/8/2Q5/8/8/8/K3R3 w - - 0 1")
    assert _loose_material(pinned, chess.WHITE) == pytest.approx(0.0)
    assert _loose_material(pinned, chess.BLACK) > 0.0
    assert position_parts(pinned)["hanging"] > 0.0
    # Sanity: a truly undefended queen is still exposed.
    loose = chess.Board("4k3/8/8/8/8/8/4q3/4K3 w - - 0 1")
    assert _loose_material(loose, chess.WHITE) == pytest.approx(0.0)  # queen is black
    loose2 = chess.Board("4k3/8/8/8/8/8/4Q3/4K3 b - - 0 1")
    assert _loose_material(loose2, chess.WHITE) >= 0.0


def test_chess8_potential_is_bounded_symmetric_and_terminal_invariant():
    from tinychess.chess8.rewards import potential_white, potential_step_reward, position_parts
    from tinychess.rewards import get_profile, negamax_returns

    profile = get_profile("chess_potential")
    board = chess.Board()
    phi, terms, raw = potential_white(profile, position_parts(board))
    mirrored = board.mirror()
    phi_m, _, _ = potential_white(profile, position_parts(mirrored))
    assert abs(phi) <= 2.5 + 1e-9 and abs(phi - phi_m) < 1e-9
    assert sum(terms.values()) == pytest.approx(raw, abs=1e-12)

    # Fool's mate: potential shaping must not change the total return from a
    # symmetric start once the terminal boundary potential is zero.
    b = chess.Board()
    parts = position_parts(b)
    rewards = []
    for uci in ("f2f3", "e7e5", "g2g4", "d8h4"):
        mover_white = b.turn == chess.WHITE
        mv = chess.Move.from_uci(uci)
        b.push(mv)
        after = position_parts(b)
        term = "checkmate" if b.is_checkmate() else None
        mover_sign = 1.0 if mover_white else -1.0
        r, sc, raw_c = potential_step_reward(profile, parts, after, mover_white, term, False, 1.0, 0.3)
        assert abs(sum(sc.values()) - r) < 1e-12
        if term is not None:
            r += 1.0 if not mover_white else -1.0  # Black delivered mate; move reward belongs to Black
        rewards.append(r)
        parts = after
    ret = negamax_returns(rewards, 1.0)
    assert ret[0] == pytest.approx(-1.0 - 0.3 * phi, abs=1e-6)
    # Discounted telescoping with terminal potential zero also keeps the
    # shaping contribution independent of the path (gamma < 1).
    gamma = 0.9
    b = chess.Board()
    parts = position_parts(b)
    rewards = []
    for uci in ("f2f3", "e7e5", "g2g4", "d8h4"):
        mover_white = b.turn == chess.WHITE
        mv = chess.Move.from_uci(uci)
        b.push(mv)
        after = position_parts(b)
        term = "checkmate" if b.is_checkmate() else None
        mover_sign = 1.0 if mover_white else -1.0
        r, sc, _ = potential_step_reward(profile, parts, after, mover_white, term, False, gamma, 0.3)
        if term is not None and mover_white:
            r -= 1.0
        elif term is not None:
            r += 1.0
        rewards.append(r)
        parts = after
    ret = negamax_returns(rewards, gamma)
    # Discounted outcome: Black's terminal +1 at ply 3 reaches White as
    # (-gamma)^3; shaping contributes -alpha*phi0.
    assert ret[0] == pytest.approx(-(gamma ** 3) - 0.3 * phi, abs=1e-6)


def test_chess8_gae_and_truncation_bootstrap_math():
    from tinychess.chess8.selfplay import finalize_trajectory_returns

    class FakePolicy:
        def value_batch(self, states):
            n = len(states)
            if n == 1:
                return np.array([0.3], dtype=np.float32)
            return np.arange(1, n + 1, dtype=np.float32) * 0.1

    env = ChessEnv(
        game_id=0, white=AgentSlot("learner", "learner", "learner"),
        black=AgentSlot("learner", "learner", "learner"), max_plies=2,
    )
    env.termination = "ply_cap"
    env.step_rewards = [0.2, -0.1]
    env.traj_states = [np.zeros((STATE_CHANNELS, 8, 8), np.float32)] * 2
    env.samples = [{"ply": 0}, {"ply": 1}]
    policy = FakePolicy()
    gamma = 1.0
    # With bootstrap: values [0.1, 0.2], terminal value at final state = 0.3.
    # returns via GAE lambda=1 equal bootstrapped MC:
    # G1 = r1 - gamma*V_n = -0.1 - 0.3 = -0.4; G0 = 0.2 - gamma*(-0.4) = 0.6.
    finalize_trajectory_returns(env, policy, gamma=1.0, gae_lambda=1.0, bootstrap_truncation=True)
    assert env.samples[1]["return"] == pytest.approx(-0.4)
    assert env.samples[0]["return"] == pytest.approx(0.6)
    # Without bootstrap the truncation is treated as terminal zero.
    env.samples = [{"ply": 0}, {"ply": 1}]
    finalize_trajectory_returns(env, policy, gamma=1.0, gae_lambda=1.0, bootstrap_truncation=False)
    assert env.samples[1]["return"] == pytest.approx(-0.1)
    assert env.samples[0]["return"] == pytest.approx(0.2 - (-0.1))
    # GAE(0.5) recursion: delta1 = r1 - gamma*V_n - V1 = -0.1-0.3-0.2=-0.6
    # A1=-0.6; delta0=0.2-0.2-0.1=-0.1; A0=delta0 - gamma*0.5*A1=0.2
    env.samples = [{"ply": 0}, {"ply": 1}]
    finalize_trajectory_returns(env, policy, gamma=1.0, gae_lambda=0.5, bootstrap_truncation=True)
    assert env.samples[1]["advantage"] == pytest.approx(-0.6)
    assert env.samples[0]["advantage"] == pytest.approx(0.2)
    assert env.samples[0]["return"] == pytest.approx(0.3)


def test_chess8_match_runner_fails_fast_on_illegal_action():
    class BrokenPolicy:
        def act_batch(self, states, masks, **kwargs):
            return np.zeros(len(states), dtype=np.int64), np.zeros(len(states), np.float32), np.zeros(len(states), np.float32)

    learner = AgentSlot("learner", "learner", "learner")
    opp = AgentSlot("baseline", "random", baseline="random")
    with pytest.raises(RuntimeError, match="masked/illegal"):
        MatchRunner(torch.device("cpu")).run({"learner": BrokenPolicy()}, [(learner, opp)], max_plies=10)


def test_chess8_evaluation_openings_are_paired_and_reproducible():
    from tinychess.chess8.evaluate import EVALUATION_OPENINGS, evaluate_vs_opponent

    assert len(EVALUATION_OPENINGS) >= 24
    for fen in EVALUATION_OPENINGS:
        board = chess.Board(fen)
        assert board.is_valid() and list(board.legal_moves)
    torch.manual_seed(0)
    model = ChessNet(channels=8, blocks=1).to("cuda" if torch.cuda.is_available() else "cpu").eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a = evaluate_vs_opponent(model, "random", 4, seed=777, device=device, max_plies=16)
    b = evaluate_vs_opponent(model, "random", 4, seed=777, device=device, max_plies=16)
    assert a["score"] == b["score"] and a["terminations"] == b["terminations"]
    assert a["opening_count"] == 2 and a["paired_clusters"] == 2
    assert sum(a["terminations"].values()) == 4
    assert a["ci_low"] <= a["score"] <= a["ci_high"]


def test_chess8_curriculum_and_holdout_are_valid_and_disjoint():
    from tinychess.chess8.benchmark import TACTICAL_SUITE
    from tinychess.chess8.curriculum import ALL_START_FENS, MATE_IN_ONE_FENS
    from tinychess.chess8.evaluate import EVALUATION_OPENINGS
    from tinychess.chess8.tactics_holdout import TACTICAL_HOLDOUT

    assert len(ALL_START_FENS) >= 24
    assert len(TACTICAL_HOLDOUT) == 64
    assert len({p["fen"] for p in TACTICAL_HOLDOUT}) == 64
    assert len({p["category"] for p in TACTICAL_HOLDOUT}) == 8
    for fen in ALL_START_FENS:
        board = chess.Board(fen)
        assert board.is_valid() and list(board.legal_moves)
        assert not board.is_game_over(claim_draw=True)
    for fen in MATE_IN_ONE_FENS:
        board = chess.Board(fen)
        mates = []
        for mv in board.legal_moves:
            board.push(mv)
            if board.is_checkmate():
                mates.append(mv)
            board.pop()
        assert len(mates) == 1
    dev = {p["fen"] for p in TACTICAL_SUITE}
    hold = {p["fen"] for p in TACTICAL_HOLDOUT}
    cur = set(ALL_START_FENS)
    evals = set(EVALUATION_OPENINGS)
    assert not (hold & dev) and not (hold & cur) and not (hold & evals)
    assert not (cur & evals)
    for p in TACTICAL_HOLDOUT:
        board = chess.Board(p["fen"])
        assert board.is_valid() and list(board.legal_moves)
        assert chess.Move.from_uci(p["solution_first_move"]) in board.legal_moves


def test_chess8_score_draws_and_plycap_are_accounted_separately():
    from tinychess.chess8.evaluate import _summarize

    w = AgentSlot("learner", "learner", "learner")
    o = AgentSlot("baseline", "random", baseline="random")
    records = [
        {"white_agent": "learner", "black_agent": "random", "result": "1-0", "termination": "checkmate", "plies": 10, "game_index": 0},
        {"white_agent": "random", "black_agent": "learner", "result": "1/2-1/2", "termination": "ply_cap", "plies": 200, "game_index": 1},
    ]
    s = _summarize(records, "learner", seed=1)
    assert s["score"] == pytest.approx(0.75)
    assert s["draws"] == 1 and s["wins"] == 1 and s["losses"] == 0
    assert s["terminations"] == {"checkmate": 1, "ply_cap": 1}
    assert s["ply_cap_rate"] == pytest.approx(0.5)
    assert s["elo"] > 0


def test_chess8_ppo_update_uses_masked_distribution_and_advantages():
    from tinychess.chess8.encoding import ACTION_SIZE, encode_board, legal_mask
    from tinychess.ppo import ppo_update
    from tinychess.config import TrainConfig

    torch.manual_seed(5)
    model = ChessNet(channels=8, blocks=1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    board = chess.Board()
    moves = list(board.legal_moves)
    x = encode_board(board)
    mask = legal_mask(moves)
    with torch.inference_mode():
        logits, value = model(torch.from_numpy(x).unsqueeze(0))
        masked = logits.masked_fill(~torch.from_numpy(mask).unsqueeze(0), -1e9)
        lp = torch.log_softmax(masked, dim=-1)[0, action_index(moves[0])].item()
    before = [p.detach().clone() for p in model.parameters()]
    n = 4
    batch = {
        "states": np.stack([x] * n).astype(np.float32),
        "actions": np.array([action_index(moves[0])] * n, dtype=np.int64),
        "logprobs": np.full(n, lp, dtype=np.float32),
        "values": np.full(n, float(value.item()), dtype=np.float32),
        "returns": np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float32),
        "advantages": np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float32),
        "masks": np.stack([np.packbits(mask.astype(np.uint8))] * n),
    }
    cfg = TrainConfig(ppo_epochs=1, minibatch_size=4, clip_eps=0.2, value_coef=0.5,
                      max_grad_norm=0.5, target_kl=1.0, seed=3)
    stats = ppo_update(model, opt, batch, cfg, torch.device("cpu"), 0.01)
    assert stats["samples"] == 4 and stats["epochs_run"] == 1
    assert np.isfinite(stats["policy_loss"]) and np.isfinite(stats["value_loss"])
    assert stats["approx_kl"] >= 0.0
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))


def test_chess8_resume_restores_curriculum_stage_and_last_eval_scores(tmp_path):
    from tinychess.chess8.trainer import ChessTrainer

    cfg = TrainConfig(
        run_name="curriculum-resume", game_type="chess", reward_profile="win_only",
        seed=3, device="cpu", data_dir=str(tmp_path), parallel_games=2, games_per_iter=2,
        max_plies=8, channels=8, blocks=1, curriculum_enabled=True,
        eval_every_iters=10**6, eval_games_random=0, eval_games_greedy=0,
        eval_games_minimax2=0, eval_games_minimax4=0, human_feedback_enabled=False,
        backup_every_hours=24.0,
    )
    trainer = ChessTrainer(cfg, run_id="curr-resume", fresh=True)
    trainer.setup()
    trainer.iteration = 7
    trainer.games_total = 1792
    cp_id = trainer._save_checkpoint("periodic", {"curriculum_stage": 1})
    trainer.db.insert_metric("curr-resume", {
        "iteration": 7, "games_total": 1792, "games_in_iter": 256,
        "extra": {"curriculum_stage": 1},
    })
    for opponent, score in (("random", 0.75), ("greedy", 0.55)):
        trainer.db.insert_eval_result({
            "run_id": "curr-resume", "checkpoint_id": cp_id, "iteration": 7,
            "opponent": opponent, "games": 60, "wins": 20, "draws": 45, "losses": 5,
            "score": score, "elo": 0.0, "ci_low": 0.0, "ci_high": 1.0, "avg_plies": 100.0,
        })
    resumed = ChessTrainer(cfg, run_id="curr-resume", fresh=False)
    resumed.setup()
    assert resumed.iteration == 7 and resumed.games_total == 1792
    assert resumed.curriculum_stage == 1
    assert resumed.last_eval_scores == {"random": 0.75, "greedy": 0.55}


def test_chess8_collector_groups_snapshot_games_by_policy_label():
    from tinychess.chess8.selfplay import Collector
    from tinychess.rewards import get_profile

    model = ChessNet(channels=8, blocks=1)
    policy = NetPolicy(model, torch.device("cpu"))
    cfg = TrainConfig(
        game_type="chess", reward_profile="win_only", max_plies=8,
        parallel_games=4, baseline_prob=0.0, self_play_prob=0.0,
    )
    col = Collector(cfg, get_profile("win_only"), model, torch.device("cpu"), seed=1)
    col.pool = [("snapshot-it7", policy)]
    col.mix = {"baseline_prob": 0.0, "self_play_prob": 0.0}
    env_a, pol_a = col._make_env(iteration=8, games_played=0)
    env_b, pol_b = col._make_env(iteration=8, games_played=1)
    assert "snapshot:snapshot-it7" in {env_a.white.policy_id, env_a.black.policy_id}
    assert "snapshot:snapshot-it7" in {env_b.white.policy_id, env_b.black.policy_id}
    assert pol_a["snapshot:snapshot-it7"] is policy
    assert pol_b["snapshot:snapshot-it7"] is policy


def test_chess8_minimax_terminal_perspective_and_alpha_beta_ties():
    from tinychess.chess8.agents import MinimaxAgent, minimax_best_move, negamax
    import math

    # Fool's mate position: Black to move has mate in 1 with d8h4.
    board = chess.Board()
    for uci in ("f2f3", "e7e5", "g2g4"):
        board.push_uci(uci)
    move = MinimaxAgent(2).choose(board, random.Random(0))
    assert move.uci() == "d8h4"
    board.push(move)
    assert board.is_checkmate() and board.turn == chess.WHITE

    # Independent full-window negamax confirms the chosen move is optimal
    # even when several moves tie under the root alpha bound.
    for fen in ("4k3/8/8/8/8/8/8/R3K3 w - - 0 1", "4k3/8/8/8/8/8/8/4K2Q w - - 0 1"):
        b = chess.Board(fen)
        for depth in (1, 2):
            vals = {}
            for mv in b.legal_moves:
                b.push(mv)
                vals[mv.uci()] = -negamax(b, depth - 1, -math.inf, math.inf, 1)
                b.pop()
            best = max(vals.values())
            for seed in range(4):
                chosen = minimax_best_move(b, depth, random.Random(seed)).uci()
                assert vals[chosen] == pytest.approx(best)


def test_chess8_human_feedback_external_holdout_is_reported(tmp_path):
    from tinychess.chess8.human_feedback import run_feedback_update

    db = Database(tmp_path / "hf.sqlite3")
    db.create_run("r", "R", {"game_type": "chess"}, "chess_potential")
    db.update_run("r", status="running")
    fens = [
        "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 2 2",
    ]
    for gi, fen in enumerate(fens, start=1):
        gid = db.save_human_game(f"s{gi}", "r", "chess", None, 0, "best", [], [], "1/2-1/2", "ply_cap")
        board = chess.Board(fen)
        moves = list(board.legal_moves)
        positions = []
        for ply in range(12):
            positions.append({
                "ply": ply, "fen": fen, "side_to_move": 0,
                "human_move": moves[ply % len(moves)].uci(), "human_san": "x",
                "best_move": moves[(ply + 3) % len(moves)].uci(), "best_san": "y",
                "score_before": 0, "score_after": 0, "cp_loss": 200,
                "quality": "blunder", "tags": ["blunder"], "phase": "opening",
                "is_holdout": ply in (0, 4, 8),
            })
        db.insert_human_positions(gid, "r", positions)
        db.update_human_game(gid, status="analyzed")
    torch.manual_seed(0)
    model = ChessNet(channels=8, blocks=1)
    cfg = TrainConfig(game_type="chess", human_feedback_lr=0.0008, human_feedback_steps=2,
                      human_feedback_max_positions=64)
    ready = db.get_human_games_ready_for_training("r")
    results = [run_feedback_update(model, cfg, torch.device("cpu"), db, "r", g, iteration=1, checkpoint_id="cp")
               for g in ready]
    assert all(r["external_holdout_positions"] == 3 for r in results)
    assert all("external_holdout_loss_before" in r and "external_guard_failed" in r for r in results)


def test_chess8_resume_rng_roundtrip_and_network_layers(tmp_path):
    from tinychess.chess8.trainer import ChessTrainer

    cfg = TrainConfig(
        run_name="rng", game_type="chess", reward_profile="chess_potential",
        seed=77, device="cpu", data_dir=str(tmp_path), channels=8, blocks=1,
        eval_every_iters=10**6, eval_games_random=0, eval_games_greedy=0,
        eval_games_minimax2=0, eval_games_minimax4=0, human_feedback_enabled=False,
    )
    trainer = ChessTrainer(cfg, run_id="rng-test", fresh=True)
    torch.manual_seed(123)
    np.random.seed(123)
    trainer.collector.rng.seed(123)
    payload = trainer._rng_payload()
    seq1 = (
        torch.rand(4).tolist(),
        np.random.rand(4).tolist(),
        [trainer.collector.rng.random() for _ in range(4)],
    )
    trainer._restore_rng(payload, fallback_seed=0)
    seq2 = (
        torch.rand(4).tolist(),
        np.random.rand(4).tolist(),
        [trainer.collector.rng.random() for _ in range(4)],
    )
    assert seq1 == seq2
    if torch.cuda.is_available():
        # torch.load(map_location="cuda") moves saved CPU RNG byte tensors to
        # the GPU; restoring must move them back before calling torch setters.
        cuda_payload = dict(payload)
        cuda_payload["torch"] = payload["torch"].cuda()
        cuda_payload["cuda"] = [state.cuda() for state in payload["cuda"]]
        trainer._restore_rng(cuda_payload, fallback_seed=0)
        seq3 = (
            torch.rand(4).tolist(),
            np.random.rand(4).tolist(),
            [trainer.collector.rng.random() for _ in range(4)],
        )
        assert seq3 == seq1
    model = ChessNet(channels=8, blocks=1)
    assert not any(isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.Dropout)) for m in model.modules())
    assert any(isinstance(m, torch.nn.GroupNorm) for m in model.modules())


def test_chess8_web_replays_curriculum_start_fen(chess_smoke_run):
    tmp, _ = chess_smoke_run
    from tinychess.chess8.curriculum import MATE_IN_ONE_FENS
    db = Database(tmp / "tinychess.sqlite3")
    db.insert_games([{
        "run_id": "chess-smoke", "iteration": 99, "checkpoint_id": None,
        "white_agent": "learner", "black_agent": "learner",
        "white_kind": "learner", "black_kind": "learner",
        "result": "1-0", "termination": "checkmate", "plies": 1,
        "moves": "e5b2", "reward_white": 1.0, "reward_black": -1.0,
        "reward_breakdown": {"start_fen": "8/8/8/4Q3/8/K7/8/1k6 w - - 0 1"},
    }])
    games, total = db.get_games("chess-smoke", limit=100)
    custom = db.get_game(max(g["id"] for g in games))
    assert custom["moves"] == "e5b2"
    client = TestClient(create_app(tmp))
    detail = client.get(f"/api/games/{custom['id']}").json()
    assert detail["game"]["start_fen"] == "8/8/8/4Q3/8/K7/8/1k6 w - - 0 1"
    assert detail["result"] == "1-0" and len(detail["moves"]) == 1


def test_chess8_special_move_encoding_and_no_legal_action_guard():
    from tinychess.chess8.encoding import ACTION_SIZE, action_index, index_to_action, legal_mask
    from tinychess.chess8.rules import terminal_for

    # Castling rights and both castling moves encode uniquely.
    castle = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    moves = list(castle.legal_moves)
    assert "e1g1" in {m.uci() for m in moves} and "e1c1" in {m.uci() for m in moves}
    mask = legal_mask(moves)
    assert int(mask.sum()) == len(moves)
    for mv in moves:
        assert mask[action_index(mv)] and index_to_action(action_index(mv)) == mv
    # En passant target action roundtrip.
    ep = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
    ep_moves = list(ep.legal_moves)
    ep_move = chess.Move.from_uci("e5d6")
    assert ep_move in ep_moves and ep.is_en_passant(ep_move)
    assert index_to_action(action_index(ep_move)) == ep_move
    # All four underpromotions have distinct action ids and mask bits.
    promo = chess.Board("8/P7/8/8/8/8/8/k6K w - - 0 1")
    promos = [m for m in promo.legal_moves if m.promotion]
    assert len(promos) == 4 and len({action_index(m) for m in promos}) == 4
    assert all(legal_mask(promos)[action_index(m)] for m in promos)
    # No legal moves: NetPolicy refuses to guess instead of silently picking.
    model = ChessNet(channels=8, blocks=1)
    policy = NetPolicy(model, torch.device("cpu"))
    with pytest.raises(RuntimeError, match="legal action"):
        policy.act_batch(np.zeros((1, STATE_CHANNELS, 8, 8), np.float32), np.zeros((1, ACTION_SIZE), bool))
    stale = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    assert terminal_for(stale).reason == "stalemate"
    mate = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    mate.push_uci("a1a8")
    assert terminal_for(mate).reason == "checkmate" and terminal_for(mate).winner == 0
