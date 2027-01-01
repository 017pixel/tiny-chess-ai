"""Batched self-play collection and evaluation matches for 8x8 chess."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import chess
import numpy as np
import torch
import torch.nn.functional as F

from ..config import TrainConfig
from ..rewards import RewardProfile, negamax_returns
from .agents import GreedyAgent, MinimaxAgent, RandomAgent
from .encoding import (
    ACTION_SIZE, action_index, encode_board, index_to_action, legal_mask,
)
from .network import ChessNet
from .rewards import (
    component_names, is_potential_profile, is_strategic_profile, move_features,
    position_parts, potential_step_reward, reward_from_features, strategic_features,
)
from .rules import (
    BLACK, WHITE, Terminal, captured_piece_type, terminal_for,
)


class NetPolicy:
    """Inference wrapper around ChessNet with legal action masking."""

    def __init__(self, model: ChessNet, device: torch.device, temperature: float = 1.0):
        self.model = model
        self.model.eval()
        self.device = device
        self.temperature = temperature

    @torch.inference_mode()
    def act_batch(
        self,
        states: np.ndarray,
        masks: np.ndarray,
        sample: bool = True,
        argmax: bool = False,
        temperature: Optional[float] = None,
        generator: Optional[torch.Generator] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = torch.from_numpy(states).to(self.device)
        mask_t = torch.from_numpy(masks).to(self.device)
        if not bool(mask_t.any(dim=-1).all().item()):
            raise RuntimeError("state without any legal action passed to policy")
        logits, values = self.model(x)
        masked = logits.masked_fill(~mask_t, -1e9)
        temp = self.temperature if temperature is None else temperature
        if argmax:
            actions = masked.argmax(dim=-1)
        elif sample:
            probs = F.softmax(masked / max(temp, 1e-6), dim=-1)
            actions = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
        else:
            actions = masked.argmax(dim=-1)
        log_probs = F.log_softmax(masked, dim=-1).gather(1, actions[:, None]).squeeze(1)
        return (
            actions.detach().cpu().numpy().astype(np.int64),
            log_probs.detach().cpu().numpy().astype(np.float32),
            values.detach().cpu().numpy().astype(np.float32),
        )

    @torch.inference_mode()
    def value_batch(self, states: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(states).to(self.device)
        _, values = self.model(x)
        return values.detach().cpu().numpy().astype(np.float32)


@dataclass
class AgentSlot:
    kind: str            # learner | snapshot | random | greedy | minimax_d2 | minimax_d3 | checkpoint
    label: str
    policy_id: Optional[str] = None
    baseline: Optional[str] = None


@dataclass
class ChessEnv:
    game_id: int
    white: AgentSlot
    black: AgentSlot
    board: chess.Board = field(default_factory=chess.Board)
    alpha: float = 0.0
    profile: Optional[RewardProfile] = None
    max_plies: int = 0
    legal: list[chess.Move] = field(init=False)
    mask: np.ndarray = field(init=False)
    step_rewards: list[float] = field(default_factory=list)
    moves_uci: list[str] = field(default_factory=list)
    samples: list[dict] = field(default_factory=list)
    components: list[dict] = field(default_factory=lambda: [dict(), dict()])
    raw_components: list[dict] = field(default_factory=lambda: [dict(), dict()])
    outcome: list[float] = field(default_factory=lambda: [0.0, 0.0])
    parts: Optional[dict[str, float]] = None
    done: bool = False
    result: Optional[str] = None
    termination: Optional[str] = None
    record: Optional[dict] = None
    rng: Optional[random.Random] = None
    store_trajectory: bool = False
    traj_states: list[np.ndarray] = field(default_factory=list)

    start_fen: Optional[str] = None

    def __post_init__(self) -> None:
        self.legal = list(self.board.legal_moves)
        self.mask = legal_mask(self.legal)

    def slot_for_turn(self) -> AgentSlot:
        return self.white if self.board.turn == chess.WHITE else self.black


def _phase(profile: Optional[RewardProfile]) -> str:
    return profile.name if profile is not None else "none"


def apply_move_to_env(
    env: ChessEnv,
    move: chess.Move,
    profile: Optional[RewardProfile],
    gamma: float,
    run_id: str,
    iteration: int,
    checkpoint_id: Optional[str],
    bootstrap_truncation: bool = False,
) -> bool:
    """Apply a move; returns True when the game finished and a record exists."""
    board = env.board
    if move not in env.legal and not board.is_legal(move):
        raise RuntimeError(f"illegal move {move.uci()} in game {env.game_id}")
    if env.store_trajectory:
        env.traj_states.append(encode_board(board))
    mover = WHITE if board.turn == chess.WHITE else BLACK
    board_before = board.copy(stack=False) if profile is not None else None
    captured_type = captured_piece_type(board, move) if profile is not None else 0
    board.push(move)
    env.moves_uci.append(move.uci())

    moves_next = list(board.legal_moves)
    terminal = terminal_for(board, env.max_plies)
    repeated = board.is_repetition(2) if profile is not None else False
    gives_check = board.is_check()

    if profile is not None:
        if is_potential_profile(profile):
            before_parts = env.parts if env.parts is not None else position_parts(board_before)
            after_parts = position_parts(board, len(moves_next))
            env.parts = after_parts
            reward, scaled_components, raw_components = potential_step_reward(
                profile, before_parts, after_parts, mover == WHITE,
                terminal.reason if terminal is not None else None,
                bootstrap_truncation, gamma, env.alpha,
            )
            for name, value in scaled_components.items():
                env.components[mover][name] = env.components[mover].get(name, 0.0) + value
            for name, value in raw_components.items():
                env.raw_components[mover][name] = env.raw_components[mover].get(name, 0.0) + value
        elif is_strategic_profile(profile):
            before_parts = env.parts if env.parts is not None else position_parts(board_before)
            after_parts = position_parts(board, len(moves_next))
            feats = strategic_features(
                board_before, move, board, captured_type, gives_check, repeated,
                moves_after=len(moves_next), parts_before=before_parts, parts_after=after_parts,
            )
            env.parts = after_parts
            reward, scaled_components, raw_components = reward_from_features(profile, feats, env.alpha)
            for name, value in scaled_components.items():
                env.components[mover][name] = env.components[mover].get(name, 0.0) + value
            for name, value in raw_components.items():
                env.raw_components[mover][name] = env.raw_components[mover].get(name, 0.0) + value
        else:
            feats = move_features(board_before, move, board, captured_type, gives_check, repeated)
            weighted = {name: profile.weights.get(name, 0.0) * feats.get(name, 0.0) for name in feats}
            reward = env.alpha * sum(weighted.values())
            for name, value in weighted.items():
                env.components[mover][name] = env.components[mover].get(name, 0.0) + env.alpha * value
                env.raw_components[mover][name] = env.raw_components[mover].get(name, 0.0) + value
        if terminal is not None and terminal.winner == mover:
            out = profile.outcome_weight
            reward += out
            env.outcome[mover] += out
        env.step_rewards.append(reward)
    else:
        env.step_rewards.append(0.0)

    if terminal is not None:
        env.done = True
        env.result = terminal.result
        env.termination = terminal.reason
        if profile is not None:
            # Legacy exact Monte-Carlo returns.  The collector overwrites these
            # with bootstrapped MC/GAE targets when trajectory mode is active.
            returns = negamax_returns(env.step_rewards, gamma)
            for sample in env.samples:
                sample["return"] = float(returns[sample["ply"]])
            names = component_names(profile)
            net = {
                "outcome": env.outcome[WHITE] - env.outcome[BLACK],
                **{
                    name: env.components[WHITE].get(name, 0.0) - env.components[BLACK].get(name, 0.0)
                    for name in names
                },
            }
            raw_net = {
                "outcome": env.outcome[WHITE] - env.outcome[BLACK],
                **{
                    name: env.raw_components[WHITE].get(name, 0.0) - env.raw_components[BLACK].get(name, 0.0)
                    for name in names
                },
            }
            g0 = float(sum(net.values()))
            rw = g0
            rb = -g0
            breakdown = {
                "alpha": env.alpha,
                "net": net,
                "raw_net": raw_net,
                "white_collected": {"outcome": env.outcome[WHITE], **env.components[WHITE]},
                "black_collected": {"outcome": env.outcome[BLACK], **env.components[BLACK]},
                "value_white": g0,
                "start_fen": env.start_fen,
            }
        else:
            rw = rb = 0.0
            breakdown = {}
        env.record = {
            "run_id": run_id,
            "iteration": iteration,
            "checkpoint_id": checkpoint_id,
            "game_index": env.game_id,
            "start_fen": env.start_fen,
            "white_agent": env.white.label,
            "black_agent": env.black.label,
            "white_kind": env.white.kind,
            "black_kind": env.black.kind,
            "result": terminal.result,
            "termination": terminal.reason,
            "plies": len(env.moves_uci),
            "moves": env.moves_uci,
            "reward_white": float(rw),
            "reward_black": float(rb),
            "reward_breakdown": breakdown,
            "created_at": time.time(),
        }
        return True

    env.legal = moves_next
    env.mask = legal_mask(moves_next)
    return False


def finalize_trajectory_returns(
    env: ChessEnv,
    learner_policy: NetPolicy,
    gamma: float,
    gae_lambda: float,
    bootstrap_truncation: bool,
) -> None:
    """Compute bootstrapped Monte-Carlo or alternating GAE targets.

    Values are side-to-move perspective, so the negamax recurrence carries a
    minus sign: G_t = r_t - gamma * G_{t+1} and
    A_t = delta_t - gamma * lambda * A_{t+1} with
    delta_t = r_t - gamma * V(s_{t+1}) - V(s_t).  Only artificial ply-cap
    truncations bootstrap; real terminal states use value zero.
    """
    if not env.samples or not env.traj_states:
        return
    n = len(env.step_rewards)
    states = np.stack(env.traj_states[:n]).astype(np.float32)
    values = learner_policy.value_batch(states)
    truncated = env.termination == "ply_cap"
    boot = 0.0
    if truncated and bootstrap_truncation:
        boot = float(learner_policy.value_batch(encode_board(env.board)[None])[0])

    if gae_lambda and gae_lambda > 0.0:
        advantages = [0.0] * n
        next_adv = 0.0
        next_value = float(boot)
        for t in range(n - 1, -1, -1):
            delta = float(env.step_rewards[t]) - gamma * next_value - float(values[t])
            adv = delta - gamma * float(gae_lambda) * next_adv
            advantages[t] = adv
            next_adv = adv
            next_value = float(values[t])
        for sample in env.samples:
            idx = int(sample["ply"])
            adv = advantages[idx]
            sample["advantage"] = float(adv)
            sample["return"] = float(adv + float(values[idx]))
    else:
        mc = [0.0] * n
        next_return = float(boot)
        for t in range(n - 1, -1, -1):
            mc[t] = float(env.step_rewards[t]) - gamma * next_return
            next_return = mc[t]
        for sample in env.samples:
            sample["return"] = float(mc[int(sample["ply"])])


class Collector:
    """Plays batches of 8x8 training games: learner vs self / snapshots / baselines."""

    def __init__(
        self,
        cfg: TrainConfig,
        profile: RewardProfile,
        learner_model: ChessNet,
        device: torch.device,
        seed: int = 0,
    ):
        self.cfg = cfg
        self.profile = profile
        self.device = device
        self.rng = random.Random(seed)
        self.learner_model = learner_model
        self.learner_policy = NetPolicy(learner_model, device)
        self.pool: list[tuple[str, NetPolicy]] = []
        self.baselines = {
            "random": RandomAgent(), "greedy": GreedyAgent(),
            "minimax_d2": MinimaxAgent(2), "minimax_d3": MinimaxAgent(3),
        }
        self.mix: Optional[dict] = None
        self._next_game_id = 0
        self._next_policy_id = 0

    def set_learner(self, model: ChessNet) -> None:
        self.learner_model = model
        self.learner_policy = NetPolicy(model, self.device)

    def add_snapshot(self, iteration: int) -> None:
        cfg_ref = self.learner_model
        clone = ChessNet(
            channels=cfg_ref.channels, blocks=cfg_ref.blocks, action_size=cfg_ref.action_size
        ).to(self.device)
        clone.load_state_dict({k: v.detach().clone() for k, v in cfg_ref.state_dict().items()})
        clone.eval()
        label = f"snapshot-it{iteration}"
        self.pool.append((label, NetPolicy(clone, self.device)))
        while len(self.pool) > self.cfg.pool_size:
            self.pool.pop(0)

    def add_snapshot_policy(self, label: str, policy: NetPolicy) -> None:
        self.pool.append((label, policy))
        while len(self.pool) > self.cfg.pool_size:
            self.pool.pop(0)

    def _new_game_id(self) -> int:
        self._next_game_id += 1
        return self._next_game_id

    def _weighted_choice(self, weights: dict[str, float]) -> str:
        items = [(k, float(v)) for k, v in weights.items() if float(v) > 0]
        total = sum(v for _, v in items)
        if not items or total <= 0:
            return "random"
        target = self.rng.random() * total
        acc = 0.0
        for name, weight in items:
            acc += weight
            if target <= acc:
                return name
        return items[-1][0]

    def _make_env(self, iteration: int, games_played: int) -> tuple[ChessEnv, dict[str, NetPolicy]]:
        cfg = self.cfg
        mix = self.mix or {}
        r = self.rng.random()
        alpha = self.profile.alpha_at(games_played, cfg.shaping_decay_games)
        policies: dict[str, NetPolicy] = {"learner": self.learner_policy}
        learner_color = WHITE if self.rng.random() < 0.5 else BLACK
        baseline_prob = float(mix.get("baseline_prob", cfg.baseline_prob))
        self_play_prob = float(mix.get("self_play_prob", cfg.self_play_prob))
        snap_prob = max(0.0, 1.0 - baseline_prob - self_play_prob)

        start_fen = None
        start_prob = float(mix.get("start_fen_prob", 0.0) or 0.0)
        start_fens = mix.get("start_fens") or []
        regular_start_prob = float(mix.get("regular_start_prob", 0.0) or 0.0)
        if regular_start_prob > 0.0:
            # Matched tactical-curriculum path: regular full games are paired
            # (same opening/start position, colours swapped), tactical starts
            # put the learner on the side to move.
            if r < regular_start_prob:
                regular_fens = mix.get("regular_start_fens") or []
                if regular_fens:
                    start_fen = regular_fens[(games_played // 2) % len(regular_fens)]
                if mix.get("regular_color_pairs", True):
                    learner_color = WHITE if games_played % 2 == 0 else BLACK
            elif start_fens and r < regular_start_prob + start_prob:
                weights = mix.get("start_fen_weights")
                if isinstance(weights, dict) and weights:
                    start_fen = self._weighted_choice(weights)
                else:
                    start_fen = self.rng.choice(start_fens)
                if mix.get("solver_to_move", False) and start_fen:
                    probe = chess.Board(start_fen)
                    learner_color = WHITE if probe.turn == chess.WHITE else BLACK
        elif start_prob > 0.0 and start_fens and self.rng.random() < start_prob:
            weights = mix.get("start_fen_weights")
            if isinstance(weights, dict) and weights:
                start_fen = self._weighted_choice(weights)
            else:
                start_fen = self.rng.choice(start_fens)
            if mix.get("solver_to_move", False) and start_fen:
                probe = chess.Board(start_fen)
                learner_color = WHITE if probe.turn == chess.WHITE else BLACK

        if r < baseline_prob:
            weights = mix.get("baseline_weights") or {"random": 0.5, "greedy": 0.5}
            name = self._weighted_choice(weights)
            base_slot = AgentSlot(kind=name, label=name, baseline=name)
            learn_slot = AgentSlot(kind="learner", label="learner", policy_id="learner")
            slots = (learn_slot, base_slot) if learner_color == WHITE else (base_slot, learn_slot)
        elif self.pool and r < baseline_prob + snap_prob:
            label, policy = self.rng.choice(self.pool)
            # Key the policy by its snapshot label, not per game: all games
            # using the same frozen opponent can then be batched into one
            # forward pass instead of running batch-size-1 calls.
            pid = f"snapshot:{label}"
            policies[pid] = policy
            snap_slot = AgentSlot(kind="snapshot", label=label, policy_id=pid)
            learn_slot = AgentSlot(kind="learner", label="learner", policy_id="learner")
            slots = (learn_slot, snap_slot) if learner_color == WHITE else (snap_slot, learn_slot)
        else:
            learn_slot = AgentSlot(kind="learner", label="learner", policy_id="learner")
            slots = (learn_slot, learn_slot)

        env = ChessEnv(
            game_id=self._new_game_id(), white=slots[0], black=slots[1],
            board=chess.Board(start_fen) if start_fen else chess.Board(),
            alpha=alpha, profile=self.profile, max_plies=int(cfg.max_plies or 0),
            rng=self.rng, start_fen=start_fen,
            store_trajectory=bool(
                float(getattr(cfg, "gae_lambda", 0.0) or 0.0) > 0.0
                or bool(getattr(cfg, "bootstrap_truncation", False))
            ),
        )
        return env, policies

    def _empty_batch(self) -> dict[str, np.ndarray]:
        from .encoding import STATE_CHANNELS
        return {
            "states": np.zeros((0, STATE_CHANNELS, 8, 8), dtype=np.float32),
            "actions": np.zeros((0,), dtype=np.int64),
            "logprobs": np.zeros((0,), dtype=np.float32),
            "values": np.zeros((0,), dtype=np.float32),
            "returns": np.zeros((0,), dtype=np.float32),
            "advantages": np.zeros((0,), dtype=np.float32),
            "masks": np.zeros((0, ACTION_SIZE // 8), dtype=np.uint8),
        }

    def collect(
        self,
        target_games: int,
        iteration: int,
        games_played_before: int,
        checkpoint_id: Optional[str],
        run_id: str,
        heartbeat_fn: Optional[Callable[[], None]] = None,
        stop_fn: Optional[Callable[[], bool]] = None,
    ) -> tuple[dict[str, np.ndarray], list[dict], bool]:
        cfg = self.cfg
        n_parallel = max(1, min(cfg.parallel_games, target_games))

        def spawn(gid_seed: int) -> tuple[ChessEnv, dict[str, NetPolicy]]:
            return self._make_env(iteration, games_played_before + gid_seed)

        envs: list[Optional[ChessEnv]] = []
        policies: dict[str, NetPolicy] = {"learner": self.learner_policy}
        started = 0
        for _ in range(n_parallel):
            env, pol = spawn(started)
            envs.append(env)
            policies.update(pol)
            started += 1

        completed = 0
        finished_games: list[dict] = []
        all_samples: list[dict] = []
        last_hb = time.monotonic()

        while completed < target_games:
            if stop_fn is not None and stop_fn():
                return self._empty_batch(), [], True
            active = [(i, e) for i, e in enumerate(envs) if e is not None]
            if not active:
                break
            if heartbeat_fn is not None and time.monotonic() - last_hb > 1.0:
                heartbeat_fn()
                last_hb = time.monotonic()

            groups: dict[tuple, list[tuple[int, ChessEnv]]] = {}
            for i, env in active:
                slot = env.slot_for_turn()
                key = ("baseline", slot.baseline) if slot.baseline else ("policy", slot.policy_id)
                groups.setdefault(key, []).append((i, env))

            moves_for_env: dict[int, chess.Move] = {}

            for key, group in groups.items():
                if key[0] == "baseline":
                    agent = self.baselines[key[1]]
                    for i, env in group:
                        moves_for_env[i] = agent.choose(env.board, self.rng)
                    continue

                policy_id = key[1]
                policy = policies[policy_id]
                states = np.stack([encode_board(env.board) for _, env in group])
                masks = np.stack([env.mask for _, env in group])
                actions, logprobs, values = policy.act_batch(states, masks, sample=True, temperature=1.0)
                is_learner = policy_id == "learner"
                for j, (i, env) in enumerate(group):
                    action = int(actions[j])
                    if not env.mask[action]:
                        raise RuntimeError(f"policy chose illegal action {action}")
                    move = index_to_action(action)
                    if move not in env.legal:
                        raise RuntimeError(f"action {action} is not a legal move")
                    moves_for_env[i] = move
                    if is_learner:
                        packed_mask = np.packbits(env.mask.astype(np.uint8)).tobytes()
                        env.samples.append({
                            "state": states[j],
                            "action": action,
                            "logprob": float(logprobs[j]),
                            "value": float(values[j]),
                            "mask": packed_mask,
                            "ply": len(env.step_rewards),
                            "game_id": env.game_id,
                        })

            for i, env in active:
                if stop_fn is not None and stop_fn():
                    return self._empty_batch(), [], True
                done = apply_move_to_env(
                    env, moves_for_env[i], self.profile, cfg.gamma, run_id, iteration, checkpoint_id,
                    bootstrap_truncation=bool(getattr(cfg, "bootstrap_truncation", False)),
                )
                if done:
                    if env.store_trajectory:
                        finalize_trajectory_returns(
                            env, self.learner_policy, cfg.gamma,
                            float(getattr(cfg, "gae_lambda", 0.0) or 0.0),
                            bool(getattr(cfg, "bootstrap_truncation", False)),
                        )
                    finished_games.append(env.record)
                    all_samples.extend(env.samples)
                    completed += 1
                    if started < target_games:
                        new_env, pol = spawn(started)
                        envs[i] = new_env
                        policies.update(pol)
                        started += 1
                    else:
                        envs[i] = None

        if not all_samples:
            return self._empty_batch(), finished_games, False

        samples_out = {
            "states": np.stack([s["state"] for s in all_samples]).astype(np.float32),
            "actions": np.array([s["action"] for s in all_samples], dtype=np.int64),
            "logprobs": np.array([s["logprob"] for s in all_samples], dtype=np.float32),
            "values": np.array([s["value"] for s in all_samples], dtype=np.float32),
            "returns": np.array([s["return"] for s in all_samples], dtype=np.float32),
            "masks": np.stack([np.frombuffer(s["mask"], dtype=np.uint8) for s in all_samples]),
        }
        if all("advantage" in s for s in all_samples):
            samples_out["advantages"] = np.array([s["advantage"] for s in all_samples], dtype=np.float32)
        elif all("advantage" not in s for s in all_samples):
            samples_out["advantages"] = np.array([s["return"] - s["value"] for s in all_samples], dtype=np.float32)
        else:
            raise RuntimeError("mixed GAE and non-GAE samples in one batch")
        return samples_out, finished_games, False


class MatchRunner:
    """Runs batched matches between network policies and fixed baselines."""

    def __init__(self, device: torch.device):
        self.device = device
        self.baselines = {
            "random": RandomAgent(),
            "greedy": GreedyAgent(),
            "minimax_d2": MinimaxAgent(2),
            "minimax_d3": MinimaxAgent(3),
        }

    def run(
        self,
        policies: dict[str, NetPolicy],
        specs: list[tuple[AgentSlot, AgentSlot]],
        run_id: str = "eval",
        iteration: int = 0,
        stochastic: bool = False,
        temperature: float = 0.8,
        epsilon: float = 0.0,
        max_plies: int = 0,
        seed: int = 12345,
        opening_fens: Optional[list[Optional[str]]] = None,
        stop_fn: Optional[Callable[[], bool]] = None,
    ) -> Optional[list[dict]]:
        if not specs:
            return []
        envs: list[Optional[ChessEnv]] = []
        for idx, (white, black) in enumerate(specs):
            fen = None
            if opening_fens is not None and idx < len(opening_fens):
                fen = opening_fens[idx]
            board = chess.Board(fen) if fen else chess.Board()
            envs.append(ChessEnv(
                game_id=idx, white=white, black=black, board=board,
                alpha=0.0, profile=None, max_plies=max_plies,
                rng=random.Random((seed + idx * 1000003) & 0x7FFFFFFFFFFFFFFF),
                start_fen=fen,
            ))
        generators: dict[str, torch.Generator] = {}
        for idx, policy_id in enumerate(sorted(policies)):
            gen = torch.Generator(device=self.device)
            gen.manual_seed((seed + idx * 7919) & 0x7FFFFFFFFFFFFFFF)
            generators[policy_id] = gen
        completed = 0
        records: list[dict] = []
        while completed < len(envs):
            if stop_fn is not None and stop_fn():
                return None
            groups: dict[tuple, list[tuple[int, ChessEnv]]] = {}
            for i, env in enumerate(envs):
                if env is None:
                    continue
                slot = env.slot_for_turn()
                key = ("baseline", slot.baseline) if slot.baseline else ("policy", slot.policy_id)
                groups.setdefault(key, []).append((i, env))
            moves_for_env: dict[int, chess.Move] = {}
            for key, group in groups.items():
                if key[0] == "baseline":
                    agent = self.baselines[key[1]]
                    for i, env in group:
                        moves_for_env[i] = agent.choose(env.board, env.rng or random.Random(seed + i))
                else:
                    policy = policies[key[1]]
                    states = np.stack([encode_board(env.board) for _, env in group])
                    masks = np.stack([env.mask for _, env in group])
                    actions, _, _ = policy.act_batch(
                        states, masks, argmax=not stochastic, sample=stochastic,
                        temperature=temperature, generator=generators.get(key[1]),
                    )
                    for j, (i, env) in enumerate(group):
                        if epsilon > 0.0 and (env.rng or random.Random(seed + i)).random() < epsilon:
                            moves_for_env[i] = (env.rng or random.Random(seed + i)).choice(env.legal)
                            continue
                        action = int(actions[j])
                        if not (0 <= action < ACTION_SIZE) or not env.mask[action]:
                            raise RuntimeError(
                                f"policy {key[1]!r} chose masked/illegal action {action} in game {env.game_id}"
                            )
                        move = index_to_action(action)
                        if move not in env.legal:
                            raise RuntimeError(
                                f"policy {key[1]!r} action {action} decoded to non-legal move {move.uci()} "
                                f"in game {env.game_id}"
                            )
                        moves_for_env[i] = move
            for i in range(len(envs)):
                env = envs[i]
                if env is None or i not in moves_for_env:
                    continue
                done = apply_move_to_env(env, moves_for_env[i], None, 1.0, run_id, iteration, None)
                if done:
                    records.append(env.record)
                    completed += 1
                    envs[i] = None
        return records


__all__ = ["NetPolicy", "AgentSlot", "ChessEnv", "Collector", "MatchRunner", "apply_move_to_env"]
