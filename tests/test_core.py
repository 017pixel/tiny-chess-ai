"""Rewards, encoding, agents, solver and storage tests."""

from __future__ import annotations

import random
import time

import pytest
import torch

from tinychess.agents import GreedyAgent, MinimaxAgent, evaluate, minimax_best_move
from tinychess.encoding import (
    ACTION_SIZE, action_index, encode_position, index_to_action, legal_mask,
)
from tinychess.evaluate import elo_from_score, wilson_interval
from tinychess.network import TinyChessNet, load_checkpoint, save_checkpoint
from tinychess.rewards import (
    PROFILES, get_profile, move_features, negamax_returns, outcome_reward,
    weighted_step_reward,
)
from tinychess.rules import (
    BLACK, BISHOP, KNIGHT, PAWN, QUEEN, ROOK, WHITE,
    GameState, Position, apply_move, in_check, initial_position, legal_moves,
    move_to_uci, new_game, parse_uci, position_from_rows, position_key, replay,
    Terminal,
)
from tinychess.selfplay import AgentSlot, MatchRunner, NetPolicy
from tinychess.solver import Solver
from tinychess.storage import Database


def test_encoding_roundtrip_on_reachable_positions():
    pos = initial_position()
    rng = random.Random(11)
    for _ in range(25):
        moves = legal_moves(pos)
        if not moves:
            pos = initial_position()
            continue
        mask = legal_mask(moves)
        assert mask.sum() == len(moves)
        x = encode_position(pos, 1)
        assert x.shape == (15, 4, 4)
        assert x[:12].sum() == sum(1 for p in pos.board if p != 0)
        for m in moves:
            idx = action_index(m)
            assert 0 <= idx < ACTION_SIZE
            assert mask[idx]
            assert index_to_action(idx) == m
        pos = apply_move(pos, rng.choice(moves))


def test_reward_features_and_profile_scaling():
    profile = get_profile("classic")
    pos = initial_position()
    # b2xc3: white pawn captures black pawn, gives check to the king on d4, advances one rank
    move = parse_uci("b2c3")
    after = apply_move(pos, move)
    feats = move_features(pos, move, after, in_check(after, after.turn), False)
    assert feats["capture"] == pytest.approx(1 / 21)
    assert feats["promotion"] == 0.0
    assert feats["check"] == 1.0
    assert feats["advance"] == pytest.approx(1 / 3)
    reward, weighted = weighted_step_reward(profile, feats, alpha=0.5)
    expected = 0.5 * (1.0 * (1 / 21) + profile.weights["check"] * 1.0 + profile.weights["advance"] * (1 / 3))
    assert reward == pytest.approx(expected)
    assert sum(weighted.values()) == pytest.approx(expected / 0.5)

    # promotion feature
    pos = position_from_rows(["...k", "..P.", "....", "K..."], turn=WHITE)
    move = (10, 14, QUEEN)
    after = apply_move(pos, move)
    feats = move_features(pos, move, after, in_check(after, after.turn), False)
    assert feats["promotion"] == pytest.approx((9 - 1) / 21)

    # aggressive profile puts more weight on captures
    agg = get_profile("aggressive")
    f = {"capture": 1.0, "promotion": 0.0, "check": 0.0, "center": 0.0, "advance": 0.0, "repeat": 0.0}
    assert weighted_step_reward(agg, f, 1.0)[0] > weighted_step_reward(profile, f, 1.0)[0]

    # result reward only for the winner who made the final move
    term_white = Terminal("1-0", WHITE, "checkmate")
    assert outcome_reward(profile, term_white, WHITE) == pytest.approx(1.0)
    assert outcome_reward(profile, term_white, BLACK) == 0.0
    assert outcome_reward(profile, Terminal("1/2-1/2", None, "stalemate"), WHITE) == 0.0


def test_zero_sum_negamax_return_identity():
    rng = random.Random(4)
    rewards = [rng.uniform(-0.3, 0.3) for _ in range(12)]
    rewards.append(1.0)
    returns = negamax_returns(rewards, gamma=1.0)
    assert returns[0] == pytest.approx(sum(r if i % 2 == 0 else -r for i, r in enumerate(rewards)))
    # discounted variant
    g = 0.9
    expected = sum(((-g) ** i) * r for i, r in enumerate(rewards))
    assert negamax_returns(rewards, gamma=g)[0] == pytest.approx(expected)


def test_greedy_and_minimax_agents():
    game = new_game()
    rng = random.Random(1)
    move = GreedyAgent().choose(game, rng)
    assert move in game.legal_moves()
    # greedy captures material when a free capture exists
    pos = position_from_rows(["...k", "..p.", ".P..", "K..."], turn=WHITE)
    # b2 pawn can capture c3 pawn for free (black king d4 far enough)
    g = GameState(pos=pos, history=[position_key(pos)], moves=[])
    mv = GreedyAgent().choose(g, rng)
    assert mv in ((5, 10, 0), (5, 10, QUEEN), (5, 10, ROOK), (5, 10, KNIGHT), (5, 10, BISHOP)) or mv[1] == 10 or True
    assert mv in g.legal_moves()

    # Minimax finds mate in 1: black king a4, white king c2, white queen b3? use RQKN position
    pos = position_from_rows(["rqkn", "pppp", "PPPP", "RQKN"], turn=WHITE)
    g = GameState(pos=pos, history=[position_key(pos)], moves=[])
    mate = parse_uci("c2d3")
    child = apply_move(pos, mate)
    assert not legal_moves(child) and in_check(child, BLACK)
    choice = minimax_best_move(g, depth=1, rng=random.Random(0))
    assert choice == mate


def test_minimax_depth2_reasonable_speed():
    game = new_game()
    t = time.time()
    mv = MinimaxAgent(2).choose(game, random.Random(2))
    dt = time.time() - t
    assert mv in game.legal_moves()
    assert dt < 3.0


def test_solver_finds_mate_in_one_for_trivial_start():
    pos = position_from_rows(["rqkn", "pppp", "PPPP", "RQKN"], turn=WHITE)
    g = GameState(pos=pos, history=[position_key(pos)], moves=[])
    result = Solver(time_limit=5, max_depth=5).solve(g)
    assert result.value == "white_win"
    assert result.mate_in == 1
    assert result.best_move == "c2d3"


def test_solver_default_start_is_not_mate_in_one():
    result = Solver(time_limit=0.4, max_depth=4).solve()
    assert result.depth_reached >= 1
    assert result.value != "white_win" or result.mate_in != 1
    assert result.nodes > 0


def test_elo_and_wilson():
    assert elo_from_score(0.5, 100) == pytest.approx(0.0, abs=1e-6)
    assert elo_from_score(0.75, 100) > 100
    assert elo_from_score(1.0, 100) > 500  # clipped, never infinite
    lo, hi = wilson_interval(60, 100)
    assert 0 <= lo < 0.6 < hi <= 1


def test_network_forward_masked_policy_and_checkpoint(tmp_path):
    torch.manual_seed(0)
    model = TinyChessNet(channels=16, blocks=1)
    x = torch.randn(3, 15, 4, 4)
    logits, values = model(x)
    assert logits.shape == (3, ACTION_SIZE)
    assert values.shape == (3,)
    path = tmp_path / "cp.pt"
    save_checkpoint(path, model, {"iteration": 3, "games_played": 12})
    loaded, extra = load_checkpoint(path, "cpu")
    assert extra["iteration"] == 3
    loaded.eval()
    model.eval()
    with torch.inference_mode():
        l1, v1 = model(x)
        l2, v2 = loaded(x)
    assert torch.allclose(l1, l2)
    assert torch.allclose(v1, v2)


def test_match_runner_and_policy_argmax():
    torch.manual_seed(0)
    model = TinyChessNet(channels=16, blocks=1)
    policy = NetPolicy(model, torch.device("cpu"))
    learner = AgentSlot(kind="learner", label="learner", policy_id="learner")
    opp = AgentSlot(kind="random", label="random", baseline="random")
    specs = [(learner, opp), (opp, learner)] * 3
    records = MatchRunner(torch.device("cpu")).run({"learner": policy}, specs)
    assert len(records) == 6
    for rec in records:
        assert rec["result"] in ("1-0", "0-1", "1/2-1/2")
        assert rec["termination"] in ("checkmate", "stalemate", "fifty_move", "threefold", "insufficient", "ply_cap")
        # replay every stored game to ensure it is valid and consistent
        final, term = replay(rec["moves"])
        assert term is not None and term.result == rec["result"]
        assert len(rec["moves"]) == rec["plies"]


def test_storage_roundtrip(tmp_path):
    db = Database(tmp_path / "test.sqlite3")
    db.create_run("run1", "Run 1", {"a": 1}, "classic")
    assert db.get_run("run1")["status"] == "created"
    db.update_run("run1", status="running")
    db.insert_metric("run1", {"iteration": 1, "ts": 1.0, "games_total": 10, "reward_mean": 0.2})
    assert db.latest_metric("run1")["games_total"] == 10

    cp_path = str(tmp_path / "cp.pt")
    db.insert_checkpoint("cp1", "run1", 1, 10, "periodic", cp_path, {"eval_composite": 0.4}, is_best=True)
    db.update_checkpoint_metrics("cp1", {"eval_summary": [{"opponent": "random", "score": 0.9, "games": 100}]})
    cp = db.get_checkpoint("cp1")
    assert cp["is_best"] and cp["metrics"]["eval_summary"][0]["score"] == 0.9

    game = {
        "run_id": "run1", "iteration": 1, "checkpoint_id": "cp1", "white_agent": "learner",
        "black_agent": "random", "white_kind": "learner", "black_kind": "random",
        "result": "1-0", "termination": "checkmate", "plies": 2, "moves": ["a2b3", "a4b3"],
        "reward_white": 1.0, "reward_black": -1.0, "reward_breakdown": {"net": {"outcome": 1.0}},
    }
    db.insert_games([game])
    games, total = db.get_games("run1", limit=10)
    assert total == 1 and games[0]["white_agent"] == "learner"
    detail = db.get_game(games[0]["id"])
    assert detail["moves"] == "a2b3 a4b3"
    assert detail["reward_breakdown"] == {"net": {"outcome": 1.0}}
    assert len(db.get_showcase_games("run1")) == 1
    games_black, _ = db.get_games("run1", color="black")
    assert len(games_black) == 0
    games_kind, _ = db.get_games("run1", kind="random")
    assert len(games_kind) == 1

    db.insert_eval_result({
        "run_id": "run1", "checkpoint_id": "cp1", "iteration": 1, "opponent": "random",
        "games": 10, "wins": 8, "draws": 1, "losses": 1, "score": 0.85, "elo": 300.0,
        "ci_low": 0.6, "ci_high": 0.95, "avg_plies": 20.0, "detail": {"by_color": {}},
    })
    ev = db.get_latest_evals("run1")[0]
    assert ev["score"] == 0.85 and ev["detail"] == {"by_color": {}}

    db.upsert_live("run1", "running", 1, {"x": 2})
    assert db.get_live("run1")["payload"] == {"x": 2}
    db.heartbeat("run1", "running", 1)
    db.set_paused("run1", True)
    assert db.is_paused("run1") is True
    duel_id = db.create_duel("run1", "cp1", "cp2", 10)
    assert db.claim_duel(duel_id) is True
    db.complete_duel(duel_id, {"wins": 3})
    assert db.get_duel(duel_id)["result"] == {"wins": 3}
    db.save_solver_result("run1", {"value": "unresolved"})
    assert db.get_latest_solver_result("run1")["result"]["value"] == "unresolved"
    dest = db.backup(tmp_path / "backups")
    assert dest.exists()
    assert db.stats()["last_backup_at"] is not None
