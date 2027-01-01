"""Offline reward/credit audit, PPO monitoring and curriculum diagnostics."""

from __future__ import annotations

import hashlib
import math
import random
from typing import Optional

import chess
import numpy as np
import pytest
import torch

from tinychess.chess8.curriculum import MATE_IN_ONE_FENS
from tinychess.chess8.encoding import STATE_CHANNELS, action_index, encode_board, legal_mask
from tinychess.chess8.network import ChessNet
from tinychess.chess8.rewards import (
    POTENTIAL_KEYS, _loose_material, component_names, position_parts,
    potential_step_reward, potential_white,
)
from tinychess.chess8.rules import terminal_for
from tinychess.chess8.selfplay import (
    AgentSlot, ChessEnv, Collector, NetPolicy, apply_move_to_env,
    finalize_trajectory_returns,
)
from tinychess.chess8.tactical_curriculum import (
    AdaptiveCurriculum, build_stage_pools, evaluate_dev_puzzles, load_curriculum,
    load_puzzle_pool, regular_control_mix,
)
from tinychess.chess8.trainer import ChessTrainer
from tinychess.config import TrainConfig
from tinychess.rewards import get_profile, negamax_returns


POTENTIAL = get_profile("chess_potential")
SLOT = AgentSlot("learner", "learner", "learner")


def _env_from_fen(fen: str, *, max_plies: int = 0, alpha: float = 0.2) -> ChessEnv:
    env = ChessEnv(
        game_id=1, white=SLOT, black=SLOT, alpha=alpha, profile=POTENTIAL,
        max_plies=max_plies,
    )
    env.board = chess.Board(fen)
    env.legal = list(env.board.legal_moves)
    env.mask = legal_mask(env.legal)
    env.start_fen = fen
    return env


def _play_sequence(fen: Optional[str], ucis: list[str], *, gamma: float, alpha: float = 0.2, max_plies: int = 0):
    env = _env_from_fen(fen or chess.STARTING_FEN, max_plies=max_plies, alpha=alpha)
    for uci in ucis:
        done = apply_move_to_env(
            env, chess.Move.from_uci(uci), POTENTIAL, gamma, "audit", 1, None,
            bootstrap_truncation=False,
        )
        if done:
            break
    return env


def _expected_start_return(fen: str, rewards: list[float], winner_is_mover: bool, gamma: float, alpha: float = 0.2) -> float:
    phi0 = potential_white(POTENTIAL, position_parts(chess.Board(fen)))[0]
    expected = -alpha * phi0
    if winner_is_mover and rewards:
        expected += (-gamma) ** (len(rewards) - 1)
    return expected


@pytest.mark.parametrize("gamma", [1.0, 0.9])
def test_reward_audit_telescoping_white_black_and_all_terminations(gamma):
    cases = [
        ("checkmate_black", None, ["f2f3", "e7e5", "g2g4", "d8h4"], "checkmate"),
        ("checkmate_white", None, ["e2e4", "e7e5", "f1c4", "b8c6", "d1h5", "g8f6", "h5f7"], "checkmate"),
        ("stalemate", "7k/4Q3/6K1/8/8/8/8/8 w - - 0 1", ["e7f7"], "stalemate"),
        ("threefold", None, ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"], "threefold"),
        ("insufficient", "4k3/8/8/8/8/8/4q3/4K3 w - - 0 1", ["e1e2"], "insufficient"),
        ("fifty_move", "4k3/8/8/8/8/8/8/4K2R w - - 99 1", ["h1h2"], "fifty_move"),
    ]
    for name, fen, ucis, expected_reason in cases:
        start_fen = fen or chess.STARTING_FEN
        env = _play_sequence(fen, ucis, gamma=gamma)
        assert env.done, name
        assert env.termination == expected_reason, (name, env.termination)
        assert env.record is not None
        assert env.record["reward_white"] == pytest.approx(-env.record["reward_black"], abs=1e-12)
        ret = negamax_returns(env.step_rewards, gamma)[0]
        winner = env.board.turn == chess.BLACK if env.result == "1-0" else False
        # For checkmate the last mover is the winner; draws carry no outcome.
        winner_is_mover = env.result != "1/2-1/2"
        expected = _expected_start_return(start_fen, env.step_rewards, winner_is_mover, gamma)
        assert ret == pytest.approx(expected, abs=1e-9), (name, ret, expected)
        if name == "checkmate_black":
            assert winner is False and ret < 0
        if name == "checkmate_white":
            assert ret > 0 or gamma < 1.0


def test_reward_audit_repetition_cycle_has_no_extra_bonus_at_gamma_one():
    ucis = ["g1f3", "g8f6", "f3g1", "f6g8"]
    env = _play_sequence(None, ucis, gamma=1.0)
    assert not env.done and env.termination is None
    assert " ".join(env.board.fen().split()[:4]) == " ".join(chess.STARTING_FEN.split()[:4])
    ret = negamax_returns(env.step_rewards, 1.0)[0]
    assert ret == pytest.approx(0.0, abs=1e-9)
    # A second cycle reaches threefold repetition and closes the terminal
    # boundary at zero potential; the total return is still -alpha*Phi(start).
    env2 = _play_sequence(None, ucis + ucis, gamma=1.0)
    assert env2.termination == "threefold"
    phi0 = potential_white(POTENTIAL, position_parts(chess.Board()))[0]
    assert negamax_returns(env2.step_rewards, 1.0)[0] == pytest.approx(-0.2 * phi0, abs=1e-9)


def test_reward_audit_potential_is_bounded_before_difference_and_never_has_motif_bonus():
    assert component_names(POTENTIAL) == tuple(k for k in POTENTIAL_KEYS if k in POTENTIAL.weights)
    assert POTENTIAL.weights["check"] == 0.0 and POTENTIAL.weights["capture"] == 0.0
    assert POTENTIAL.weights["tactics"] == 0.0 and POTENTIAL.weights["repeat"] == 0.0
    # Huge raw terms are bounded in Phi before the difference; no clipped raw
    # delta shortcut can bypass the bounded potential.
    huge = {k: 0.0 for k in POTENTIAL_KEYS}
    huge.update({"material": 1000.0, "hanging": -500.0, "development": 500.0})
    phi, terms, raw = potential_white(POTENTIAL, huge)
    assert abs(phi) <= 2.5 + 1e-12
    assert abs(raw) > 100.0
    before = position_parts(chess.Board())
    after = position_parts(chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"))
    reward, scaled, raw_terms = potential_step_reward(
        POTENTIAL, before, after, True, None, False, 0.9, 0.2,
    )
    sign_before = potential_white(POTENTIAL, before)[0]
    sign_after = potential_white(POTENTIAL, after)[0]
    assert reward == pytest.approx(0.2 * (0.9 * sign_after - sign_before), abs=1e-12)
    assert sum(scaled.values()) == pytest.approx(reward, abs=1e-12)
    assert abs(sum(raw_terms.values())) > 0.0
    # Illegal moves are rejected by the environment and legal masks stay exact.
    env = _env_from_fen(chess.STARTING_FEN)
    with pytest.raises(RuntimeError, match="illegal move"):
        apply_move_to_env(env, chess.Move.from_uci("e2e5"), POTENTIAL, 1.0, "audit", 1, None)


def test_reward_audit_terminal_potential_zero_and_truncation_bootstrap_sign():
    fen = "7k/4Q3/6K1/8/8/8/8/8 w - - 0 1"
    before = position_parts(chess.Board(fen))
    board = chess.Board(fen)
    board.push_uci("e7f7")
    note = terminal_for(board)
    assert note is not None and note.reason == "stalemate"
    after = position_parts(board)
    # True terminal -> Phi_terminal = 0, independent of the post-move board.
    r_term, _, _ = potential_step_reward(POTENTIAL, before, after, True, "stalemate", False, 1.0, 0.2)
    phi_before = potential_white(POTENTIAL, before)[0]
    assert r_term == pytest.approx(-0.2 * phi_before, abs=1e-12)
    # Ply-cap with bootstrap uses a normal transition, not terminal-zero.
    r_boot, _, _ = potential_step_reward(POTENTIAL, before, after, True, "ply_cap", True, 1.0, 0.2)
    phi_after = potential_white(POTENTIAL, after)[0]
    assert r_boot == pytest.approx(0.2 * (phi_after - phi_before), abs=1e-12)

    class ConstantPolicy:
        def __init__(self, boot):
            self.boot = boot

        def value_batch(self, states):
            if len(states) == 1:
                return np.array([self.boot], dtype=np.float32)
            return np.zeros(len(states), dtype=np.float32)

    # Truncation after two plies: White is side to move in the final state,
    # so the bootstrapped value enters the White return with +gamma^2.
    env = _env_from_fen(chess.STARTING_FEN, max_plies=2)
    for uci in ("e2e4", "e7e5"):
        apply_move_to_env(env, chess.Move.from_uci(uci), POTENTIAL, 1.0, "audit", 1, None,
                          bootstrap_truncation=True)
    env.traj_states = [encode_board(chess.Board()) for _ in range(2)]
    env.samples = [{"ply": 0}, {"ply": 1}]
    finalize_trajectory_returns(env, ConstantPolicy(0.5), gamma=1.0, gae_lambda=1.0,
                                bootstrap_truncation=True)
    # G0 = r0 - r1 + V_final(White); r0/r1 from shaping.
    r = env.step_rewards
    assert env.samples[0]["return"] == pytest.approx(r[0] - r[1] + 0.5, abs=1e-6)
    # Truncation after three plies: final side to move is Black, so the same
    # numeric value enters with a negative sign from White's perspective.
    env3 = _env_from_fen(chess.STARTING_FEN, max_plies=3)
    for uci in ("e2e4", "e7e5", "g1f3"):
        apply_move_to_env(env3, chess.Move.from_uci(uci), POTENTIAL, 1.0, "audit", 1, None,
                          bootstrap_truncation=True)
    env3.traj_states = [encode_board(chess.Board()) for _ in range(3)]
    env3.samples = [{"ply": 0}, {"ply": 1}, {"ply": 2}]
    finalize_trajectory_returns(env3, ConstantPolicy(0.5), gamma=1.0, gae_lambda=1.0,
                                bootstrap_truncation=True)
    r3 = env3.step_rewards
    assert env3.samples[0]["return"] == pytest.approx(r3[0] - r3[1] + r3[2] - 0.5, abs=1e-6)


def test_reward_audit_fen_edge_cases_see_check_mate_and_underpromotion():
    fens = [
        "8/8/4k3/3N4/2P5/8/8/K7 w - - 0 1",                    # apparently free knight
        "4k3/4b3/8/2Q5/8/8/8/K3R3 w - - 0 1",                  # pinned bishop / legal SEE
        "4k3/2n5/8/3q4/4P3/8/8/4K3 w - - 0 1",                 # SEE recapture: 9 - 1 = 8
        "4k3/8/8/8/8/8/4q3/4K3 w - - 0 1",                     # check / legal capture reply
        "r1bqkbnr/p1ppQ3/np4pp/5P2/8/PPP5/3P1PPP/RNB1KBNR b KQkq - 0 8",  # check / countercheck
        "8/8/8/4Q3/8/K7/8/1k6 w - - 0 1",                      # mate in one
        "8/P7/8/8/8/8/8/k6K w - - 0 1",                        # underpromotion
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",                # castling rights
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",                   # en passant
        "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",                      # stalemate
    ]
    for fen in fens:
        board = chess.Board(fen)
        assert board.is_valid()
        parts = position_parts(board)
        mirrored = position_parts(board.mirror())
        phi = potential_white(POTENTIAL, parts)[0]
        phi_m = potential_white(POTENTIAL, mirrored)[0]
        assert math.isfinite(phi) and abs(phi) <= 2.5 + 1e-9
        assert phi + phi_m == pytest.approx(0.0, abs=1e-9), fen
    # Check / countercheck: the reply to a check is itself a check after a
    # queen sacrifice-like capture; legal moves and potential stay finite.
    counter = chess.Board("r1bqkbnr/p1ppQ3/np4pp/5P2/8/PPP5/3P1PPP/RNB1KBNR b KQkq - 0 8")
    assert counter.is_check()
    counter_reply = chess.Move.from_uci("d8e7")
    assert counter_reply in counter.legal_moves
    counter.push(counter_reply)
    assert counter.is_check()
    # Legal SEE counterstrike and pinned defence.
    recapture = chess.Board("4k3/2n5/8/3q4/4P3/8/8/4K3 w - - 0 1")
    assert _loose_material(recapture, chess.BLACK) == pytest.approx(8.0)
    assert _loose_material(recapture, chess.WHITE) == pytest.approx(1.0)
    pinned = chess.Board("4k3/4b3/8/2Q5/8/8/8/K3R3 w - - 0 1")
    assert _loose_material(pinned, chess.WHITE) == pytest.approx(0.0)
    assert _loose_material(pinned, chess.BLACK) > 0.0
    # Mate-in-one terminal reward still goes to the mover, with zero terminal
    # potential, and the mating move is legal.
    mate_board = chess.Board("8/8/8/4Q3/8/K7/8/1k6 w - - 0 1")
    mate_move = chess.Move.from_uci("e5b2")
    assert mate_board.is_legal(mate_move)
    env = _env_from_fen(mate_board.fen())
    done = apply_move_to_env(env, mate_move, POTENTIAL, 1.0, "audit", 1, None)
    assert done and env.termination == "checkmate" and env.record["result"] == "1-0"
    assert env.record["reward_white"] > 0 > env.record["reward_black"]
    # Underpromotion is legal, encoded distinctly and yields a bounded step reward.
    promo = chess.Board("8/P7/8/8/8/8/8/k6K w - - 0 1")
    promo_moves = [chess.Move.from_uci(u) for u in ("a7a8q", "a7a8r", "a7a8b", "a7a8n")]
    assert all(m in promo.legal_moves for m in promo_moves)
    assert len({action_index(m) for m in promo_moves}) == 4
    assert all(legal_mask(promo_moves)[action_index(m)] for m in promo_moves)
    before_parts = position_parts(promo)
    potentials = {}
    for move in promo_moves:
        after = promo.copy(stack=False)
        after.push(move)
        reward, scaled, _ = potential_step_reward(
            POTENTIAL, before_parts, position_parts(after), True, None, False, 1.0, 0.2,
        )
        assert math.isfinite(reward) and sum(scaled.values()) == pytest.approx(reward, abs=1e-12)
        potentials[move.uci()] = potential_white(POTENTIAL, position_parts(after))[0]
    assert potentials["a7a8q"] > potentials["a7a8n"]


def test_reward_audit_intentional_sacrifice_is_not_blocked_and_outcome_dominates():
    # A real mating line for White and an independent mate line for White from
    # the same start have the same start potential: at gamma=1 their shaped
    # return differs only by the outcome, never by capture/check motifs.
    line_a = ["f2f3", "e7e5", "g2g4", "d8h4"]       # Black wins fool's mate
    # Mirrored: White wins Scholar's mate; both start from the same board.
    line_b = ["e2e4", "e7e5", "f1c4", "b8c6", "d1h5", "g8f6", "h5f7"]
    env_a = _play_sequence(None, line_a, gamma=1.0)
    env_b = _play_sequence(None, line_b, gamma=1.0)
    phi0 = potential_white(POTENTIAL, position_parts(chess.Board()))[0]
    assert negamax_returns(env_a.step_rewards, 1.0)[0] == pytest.approx(-1.0 - 0.2 * phi0, abs=1e-9)
    assert negamax_returns(env_b.step_rewards, 1.0)[0] == pytest.approx(+1.0 - 0.2 * phi0, abs=1e-9)
    # A queen sacrifice move can receive negative shaping without any hard
    # veto; its potential delta is purely the bounded potential difference.
    board = chess.Board("4k3/8/8/8/8/8/3Q4/4K3 w - - 0 1")
    before = position_parts(board)
    # Move the queen next to the black king where it can be captured over
    # the next moves; the step reward is finite and not special-cased.
    move = chess.Move.from_uci("d2d7")
    assert board.is_legal(move)
    board.push(move)
    after = position_parts(board)
    reward, scaled, _ = potential_step_reward(
        POTENTIAL, before, after, True, None, False, 1.0, 0.2,
    )
    assert math.isfinite(reward) and reward < 0.0
    assert sum(scaled.values()) == pytest.approx(reward, abs=1e-12)


def test_ppo_monitoring_raw_log_ratio_clip_and_gradient():
    from tinychess.ppo import ppo_update

    torch.manual_seed(11)
    model = ChessNet(channels=8, blocks=1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    board = chess.Board()
    x = encode_board(board)
    moves = list(board.legal_moves)
    mask = legal_mask(moves)
    action = action_index(moves[0])
    with torch.inference_mode():
        logits, value = model(torch.from_numpy(x).unsqueeze(0))
        masked = logits.masked_fill(~torch.from_numpy(mask).unsqueeze(0), -1e9)
        lp = torch.log_softmax(masked, dim=-1)[0, action].item()
    n = 4
    old_lp = lp - math.log(2.0)  # new/old ratio is exactly 2 before the step
    batch = {
        "states": np.stack([x] * n).astype(np.float32),
        "actions": np.array([action] * n, dtype=np.int64),
        "logprobs": np.full(n, old_lp, dtype=np.float32),
        "values": np.zeros(n, dtype=np.float32),
        "returns": np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float32),
        "advantages": np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float32),
        "masks": np.stack([np.packbits(mask.astype(np.uint8))] * n),
    }
    saved = {k: v.copy() for k, v in batch.items()}
    cfg = TrainConfig(
        ppo_epochs=1, minibatch_size=4, clip_eps=0.2, value_coef=0.5,
        max_grad_norm=100.0, target_kl=1.0, seed=3,
    )
    stats = ppo_update(model, opt, batch, cfg, torch.device("cpu"), 0.01)
    assert stats["samples"] == 4 and stats["epochs_run"] == 1
    assert stats["clip_frac"] == pytest.approx(1.0)
    assert stats["log_ratio_mean"] == pytest.approx(math.log(2.0), abs=1e-4)
    assert stats["log_ratio_max_abs"] == pytest.approx(math.log(2.0), abs=1e-4)
    assert stats["approx_kl"] == pytest.approx(1.0 - math.log(2.0), abs=1e-4)
    assert stats["grad_norm"] > 0.0 and math.isfinite(stats["grad_norm"])
    assert stats["return_mean"] == pytest.approx(0.0)
    assert stats["return_std"] == pytest.approx(1.0)
    assert stats["advantage_mean"] == pytest.approx(0.0)
    assert stats["advantage_std"] == pytest.approx(1.0)
    for key in ("logprobs", "returns", "advantages", "actions"):
        assert np.array_equal(batch[key], saved[key]), f"PPO mutated batch field {key}"


def test_ppo_trainer_uses_a_fresh_on_policy_batch_every_iteration(tmp_path, monkeypatch):
    import tinychess.chess8.trainer as trainer_mod

    cfg = TrainConfig(
        run_name="fresh-batch", game_type="chess", reward_profile="win_only",
        seed=13, device="cpu", data_dir=str(tmp_path), parallel_games=2,
        games_per_iter=2, max_iterations=2, max_plies=4, ppo_epochs=1,
        minibatch_size=2, channels=8, blocks=1, eval_every_iters=10**6,
        eval_games_random=0, eval_games_greedy=0, eval_games_minimax2=0,
        eval_games_minimax4=0, human_feedback_enabled=False,
        checkpoint_every_iters=10, backup_every_hours=24.0,
    )
    trainer = ChessTrainer(cfg, run_id="fresh-batch", fresh=True)
    collected: list[str] = []
    updated: list[str] = []
    original_collect = trainer.collector.collect
    original_ppo = trainer_mod.ppo_update

    def digest(batch):
        h = hashlib.sha256()
        for key in ("states", "actions", "logprobs", "returns", "advantages"):
            arr = np.ascontiguousarray(batch[key])
            h.update(key.encode())
            h.update(arr.tobytes())
        return h.hexdigest()

    def wrapped_collect(*args, **kwargs):
        batch, games, aborted = original_collect(*args, **kwargs)
        collected.append(digest(batch))
        return batch, games, aborted

    def wrapped_ppo(model, optimizer, batch, *args, **kwargs):
        updated.append(digest(batch))
        return original_ppo(model, optimizer, batch, *args, **kwargs)

    monkeypatch.setattr(trainer.collector, "collect", wrapped_collect)
    monkeypatch.setattr(trainer_mod, "ppo_update", wrapped_ppo)
    trainer.run()
    assert len(collected) == 2 and len(updated) == 2
    assert collected == updated
    assert len(set(updated)) == 2
    assert trainer.iteration == 2 and trainer.games_total == 4


def test_evaluation_summary_separates_win_rate_score_and_real_draws():
    from tinychess.chess8.evaluate import _summarize

    records = [
        {"white_agent": "learner", "black_agent": "random", "result": "1-0", "termination": "checkmate", "plies": 10, "game_index": 0},
        {"white_agent": "random", "black_agent": "learner", "result": "1/2-1/2", "termination": "ply_cap", "plies": 200, "game_index": 1},
        {"white_agent": "learner", "black_agent": "random", "result": "1/2-1/2", "termination": "stalemate", "plies": 30, "game_index": 2},
        {"white_agent": "random", "black_agent": "learner", "result": "1-0", "termination": "checkmate", "plies": 20, "game_index": 3},
    ]
    summary = _summarize(records, "learner", seed=7)
    assert summary["wins"] == 1 and summary["draws"] == 2 and summary["losses"] == 1
    assert summary["win_rate"] == pytest.approx(0.25)
    assert summary["score"] == pytest.approx(0.5)
    assert summary["ply_cap_draws"] == 1 and summary["ply_cap_rate"] == pytest.approx(0.25)
    assert summary["real_draws"] == 1 and summary["real_draw_rate"] == pytest.approx(0.25)
    assert summary["win_rate"] != summary["score"]


def test_tactical_curriculum_scheduler_advance_regression_and_majority_regular():
    stage_pools = {
        0: [{"fen": MATE_IN_ONE_FENS[0], "motif": "elementary"}],
        1: [{"fen": chess.STARTING_FEN, "motif": "fork"}],
    }
    cur = AdaptiveCurriculum(
        stage_pools, dev_puzzles=[{"fen_after_setup": MATE_IN_ONE_FENS[0], "user_moves": ["e5b2"]}],
        fraction=0.30,
    )
    assert cur.current_stage == 0
    e1 = cur.record_dev_check(81, 100)
    assert not e1["advanced"] and cur.current_stage == 0
    e2 = cur.record_dev_check(85, 100)
    assert e2["advanced"] and cur.current_stage == 1
    mix = cur.mix(baseline_prob=0.35, self_play_prob=0.30)
    assert mix["regular_start_prob"] == pytest.approx(0.70)
    assert mix["start_fen_prob"] == pytest.approx(0.30)
    assert mix["regular_start_prob"] > mix["start_fen_prob"]
    assert sum(mix["start_fen_weights"].values()) == pytest.approx(1.0)
    assert set(mix["start_fens"]) == {MATE_IN_ONE_FENS[0], chess.STARTING_FEN}
    assert mix["start_fen_weights"][MATE_IN_ONE_FENS[0]] > 0.0
    # Regression (<50%) reinforces the old elementary stage, increasing its
    # share without making tactical starts the majority of games.
    e3 = cur.record_dev_check(30, 100)
    assert e3["reinforced"] and cur.state.reinforce_old
    regressed = cur.mix()
    assert regressed["start_fen_weights"][MATE_IN_ONE_FENS[0]] > mix["start_fen_weights"][MATE_IN_ONE_FENS[0]]
    assert regressed["regular_start_prob"] == pytest.approx(0.70)
    # Medium result resets the consecutive-success counter.
    cur2 = AdaptiveCurriculum(stage_pools, fraction=0.30)
    cur2.record_dev_check(81, 100)
    cur2.record_dev_check(60, 100)
    assert cur2.state.consecutive_success == 0 and cur2.current_stage == 0
    # Persistence round-trip.
    cur.load_state(cur.state_dict())
    assert cur.current_stage == 1 and cur.state.reinforce_old


def test_tactical_curriculum_loader_is_valid_deduped_and_dev_eval_deterministic(tmp_path):
    records = [
        {
            "puzzle_id": "p1", "fen_after_setup": MATE_IN_ONE_FENS[0],
            "user_moves": ["e5b2"], "opponent_replies": [], "motif": "mate_in_1",
            "rating": 800,
        },
        {
            "puzzle_id": "p2", "fen_after_setup": "4k3/8/8/8/8/8/8/4K2R w - - 0 1",
            "user_moves": ["h1h2"], "opponent_replies": [], "motif": "endgame",
            "rating": 900,
        },
        {
            "puzzle_id": "invalid", "fen_after_setup": "not-a-fen",
            "user_moves": ["e2e4"], "motif": "fork",
        },
    ]
    import json
    path = tmp_path / "train_pool.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    loaded = load_puzzle_pool(path)
    assert {r["puzzle_id"] for r in loaded} == {"p1", "p2"}
    stages = build_stage_pools(loaded)
    assert 0 in stages and any(r["fen"] == MATE_IN_ONE_FENS[0] for r in stages[0])
    cur = load_curriculum(path, None, fraction=0.3)
    assert cur.stage_pools
    # Dev evaluator is deterministic and returns a legal-move-only score.
    torch.manual_seed(4)
    model = ChessNet(channels=8, blocks=1).eval()
    dev = [{"puzzle_id": "p1", "fen_after_setup": MATE_IN_ONE_FENS[0],
            "user_moves": ["e5b2"], "opponent_replies": []}]
    r1 = evaluate_dev_puzzles(model, torch.device("cpu"), dev, max_puzzles=1)
    r2 = evaluate_dev_puzzles(model, torch.device("cpu"), dev, max_puzzles=1)
    assert r1 == r2 and r1["total"] == 1 and r1["solve_rate"] in (0.0, 1.0)


class _FakeOracle:
    depth = 8
    nodes = None

    def __init__(self, scores_by_fen=None):
        self.scores = scores_by_fen or {}
        self._default = None

    def evaluate(self, fen):
        from tinychess.chess8.puzzle_eval import EngineScore
        return self.scores.get(fen, EngineScore(cp=0, depth=8))


def test_puzzle_eval_assessment_equivalence_mate_miss_and_paired_ci():
    from tinychess.chess8.puzzle_eval import (
        EngineScore, assess_move, paired_bootstrap_diff, paired_comparison,
        summarize_puzzle_records,
    )

    board = chess.Board("8/8/8/4Q3/8/K7/8/1k6 w - - 0 1")
    mate_move = chess.Move.from_uci("e5b2")
    best = EngineScore(cp=None, mate=1, depth=8)
    oracle = _FakeOracle()
    good = assess_move(oracle, board, mate_move, "e5b2", best_score=best)
    assert good["accepted"] and good["checkmate"] and not good["mate_miss"]
    assert good["cp_loss"] == 0.0 and good["legal"]
    # A legal non-mating move misses the forced mate.
    other = chess.Move.from_uci("e5e8")
    assert board.is_legal(other)
    bad = assess_move(oracle, board, other, "e5b2", best_score=best)
    assert bad["legal"] and bad["mate_miss"] and not bad["accepted"]
    assert bad["cp_loss"] is None
    # Equal-move acceptance by CP threshold on a non-mate position: fake
    # oracle returns 0 for the opponent, so candidate has 0 CP and best CP is
    # 100 -> loss 100 > alt_cp 50 is rejected, but 40 is accepted.
    board2 = chess.Board("4k3/8/8/8/8/8/8/4K2R w - - 0 1")
    mv = chess.Move.from_uci("h1h2")
    high_best = EngineScore(cp=100, depth=8)
    rejected = assess_move(oracle, board2, mv, "a1a2", best_score=high_best, alt_cp=50)
    assert rejected["cp_loss"] == 100.0 and not rejected["accepted"] and rejected["blunder"] is False
    low_best = EngineScore(cp=40, depth=8)
    accepted = assess_move(oracle, board2, mv, "a1a2", best_score=low_best, alt_cp=50)
    assert accepted["cp_loss"] == 40.0 and accepted["accepted"]
    assert EngineScore(cp=50).negate().cp == -50
    assert EngineScore(mate=2).negate().mate == -2
    assert EngineScore(mate=1).scalar() > EngineScore(mate=2).scalar() > EngineScore(cp=0).scalar()
    # Paired bootstrap over identical puzzle ids.
    a = [1, 0, 1, 1, 0, 1, 0, 1]
    b = [0, 0, 1, 0, 0, 1, 0, 0]
    diff = paired_bootstrap_diff(a, b, seed=1, resamples=200)
    assert diff["diff"] == pytest.approx(0.375)
    assert diff["ci_low"] <= diff["diff"] <= diff["ci_high"]
    rec_a = [{"puzzle_id": f"p{i}", "top1_accepted": bool(a[i]), "top3_accepted": True,
              "solution_accepted": bool(a[i]), "solution_exact": bool(a[i]),
              "blunder": False, "mate_case": False, "mate_miss": False,
              "cp_loss": 0.0, "illegal_moves": 0}
             for i in range(8)]
    rec_b = [{"puzzle_id": f"p{i}", "top1_accepted": bool(b[i]), "top3_accepted": True,
              "solution_accepted": bool(b[i]), "solution_exact": bool(b[i]),
              "blunder": True, "mate_case": False, "mate_miss": False,
              "cp_loss": 100.0, "illegal_moves": 0}
             for i in range(8)]
    res_a = {"per_puzzle": rec_a}
    res_b = {"per_puzzle": rec_b}
    comp = paired_comparison(res_a, res_b, seed=1, resamples=200)
    assert comp["top1_accepted"]["diff"] == pytest.approx(0.375)
    assert comp["blunder"]["diff"] == pytest.approx(-1.0)
    summary = summarize_puzzle_records(rec_a)
    assert summary["count"] == 8 and summary["top1_rate"] == pytest.approx(0.625)
    assert summary["illegal_moves"] == 0


def test_research_split_helpers_and_configs_are_matched():
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "research_build_puzzle_splits", root / "scripts" / "research_build_puzzle_splits.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rng = random.Random(7)
    for _ in range(20):
        b = chess.Board()
        for _ in range(rng.randint(0, 30)):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
        fen = b.fen()
        assert mod.mirror_fen4(fen) == " ".join(chess.Board(fen).mirror().fen().split()[:4])
    # Lichess FEN is before Moves[0]; solver position is after applying it.
    row = [
        "test1", "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "e7e5 g1f3 b8c6 f1c4", "1200", "80", "95", "2000",
        "opening developing", "https://lichess.org/game/AbCdEfGh/black#4", "",
    ]
    rec = mod._process_row(row, set(), set())
    assert rec is not None
    assert rec["setup_move"] == "e7e5" and rec["fen_after_setup"].split()[1] == "w"
    assert rec["user_moves"] == ["g1f3", "f1c4"]
    assert rec["colour"] == "white" and rec["motif"] == "control"
    pre = rec["canonical_fen"]
    mir = mod.mirror_fen4(pre)
    assert "f:" + min(pre, mir) in rec["keys"]
    assert mod._normalize_game_id("https://lichess.org/game/AbCdEfGh/black#4") == "abcdefgh"

    control = TrainConfig.load(root / "configs" / "research" / "control_potential_524k.json")
    curriculum = TrainConfig.load(root / "configs" / "research" / "curriculum_potential_524k.json")
    assert control.init_checkpoint.endswith("chess-potential-s101-it2050-g524800.pt")
    assert curriculum.init_checkpoint == control.init_checkpoint
    assert control.seed == curriculum.seed and control.max_iterations == curriculum.max_iterations
    assert control.data_dir != curriculum.data_dir
    assert control.regular_opening_pairs_enabled and not control.tactical_curriculum_enabled
    assert curriculum.tactical_curriculum_enabled and not curriculum.regular_opening_pairs_enabled
    for field in ("reward_profile", "gamma", "gae_lambda", "bootstrap_truncation", "learning_rate",
                  "ppo_epochs", "minibatch_size", "clip_eps", "baseline_prob", "self_play_prob",
                  "eval_games_random", "eval_games_greedy", "eval_games_minimax2",
                  "channels", "blocks"):
        assert getattr(control, field) == getattr(curriculum, field), field


def test_collector_regular_color_pairs_and_tactical_solver_to_move():
    torch.manual_seed(2)
    model = ChessNet(channels=8, blocks=1).eval()
    cfg = TrainConfig(
        game_type="chess", reward_profile="chess_potential", max_plies=8,
        parallel_games=2, baseline_prob=0.35, self_play_prob=0.30,
    )
    col = Collector(cfg, POTENTIAL, model, torch.device("cpu"), seed=5)
    # Force baseline opponents so a single learner slot is identifiable even
    # though the regular pair colours alternate.
    col.mix = regular_control_mix(baseline_prob=1.0, self_play_prob=0.0)
    colors = []
    for idx in range(4):
        env, _ = col._make_env(iteration=1, games_played=idx)
        colors.append("white" if env.white.kind == "learner" else "black")
    assert colors == ["white", "black", "white", "black"]
    # Black-to-move tactical start puts the learner on Black (solver side).
    black_fen = chess.Board(MATE_IN_ONE_FENS[0]).mirror().fen()
    assert chess.Board(black_fen).is_valid()
    assert chess.Board(black_fen).turn == chess.BLACK
    col.mix = {
        "regular_start_prob": 0.0, "start_fen_prob": 1.0,
        "start_fens": [black_fen], "start_fen_weights": {black_fen: 1.0},
        "solver_to_move": True, "baseline_prob": 1.0, "self_play_prob": 0.0,
    }
    env, _ = col._make_env(iteration=1, games_played=0)
    assert env.start_fen == black_fen
    assert env.board.turn == chess.BLACK
    assert env.black.kind == "learner"
