"""Batched self-play collection and batched evaluation matches."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .agents import GreedyAgent, MinimaxAgent, RandomAgent, baseline_agent
from .config import TrainConfig
from .encoding import (
    ACTION_SIZE, action_index, encode_position, index_to_action, legal_mask,
)
from .network import TinyChessNet
from .rewards import (
    COMPONENT_NAMES, RewardProfile, move_features, negamax_returns, outcome_reward,
    weighted_step_reward,
)
from .rules import (
    BLACK, WHITE, GameState, Move, Terminal, in_check, move_to_uci, new_game,
)


class NetPolicy:
    """Inference wrapper around TinyChessNet with legal action masking."""

    def __init__(self, model: TinyChessNet, device: torch.device, temperature: float = 1.0):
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
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = torch.from_numpy(states).to(self.device)
        mask_t = torch.from_numpy(masks).to(self.device)
        logits, values = self.model(x)
        masked = logits.masked_fill(~mask_t, -1e9)
        temp = self.temperature if temperature is None else temperature
        if argmax:
            actions = masked.argmax(dim=-1)
        elif sample:
            probs = F.softmax(masked / max(temp, 1e-6), dim=-1)
            actions = torch.multinomial(probs, 1).squeeze(-1)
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
    kind: str            # learner | snapshot | random | greedy | net
    label: str           # human-readable agent label stored with games
    policy_id: Optional[str] = None
    baseline: Optional[str] = None


@dataclass
class GameEnv:
    game_id: int
    white: AgentSlot
    black: AgentSlot
    alpha: float = 0.0
    profile: Optional[RewardProfile] = None
    state: GameState = field(default_factory=new_game)
    legal: list[Move] = field(init=False)
    mask: np.ndarray = field(init=False)
    step_rewards: list[float] = field(default_factory=list)
    moves_uci: list[str] = field(default_factory=list)
    samples: list[dict] = field(default_factory=list)
    components: list[dict] = field(default_factory=lambda: [dict(), dict()])
    outcome: list[float] = field(default_factory=lambda: [0.0, 0.0])
    done: bool = False
    result: Optional[str] = None
    termination: Optional[str] = None
    record: Optional[dict] = None

    def __post_init__(self) -> None:
        self.legal = self.state.legal_moves()
        self.mask = legal_mask(self.legal)

    def slot_for_turn(self) -> AgentSlot:
        return self.white if self.state.pos.turn == WHITE else self.black


def _terminal_or_moves(env: GameEnv) -> tuple[list[Move], Optional[Terminal]]:
    moves = env.state.legal_moves()
    return moves, env.state.terminal(moves)


def apply_move_to_env(
    env: GameEnv,
    move: Move,
    profile: Optional[RewardProfile],
    gamma: float,
    run_id: str,
    iteration: int,
    checkpoint_id: Optional[str],
) -> bool:
    """Apply a move; returns True when the game finished and a record exists."""
    state = env.state
    pos_before = state.pos
    mover = pos_before.turn
    state.push(move)
    env.moves_uci.append(move_to_uci(move))
    ply = len(env.step_rewards)
    moves_next, terminal = _terminal_or_moves(env)
    repeated = state.history.count(state.key()) > 1
    gives_check = in_check(state.pos, state.pos.turn)

    if profile is not None:
        feats = move_features(pos_before, move, state.pos, gives_check, repeated)
        weighted = {name: profile.weights.get(name, 0.0) * feats.get(name, 0.0) for name in COMPONENT_NAMES}
        shaping_scaled = env.alpha * sum(weighted.values())
        reward = shaping_scaled
        for name, value in weighted.items():
            env.components[mover][name] = env.components[mover].get(name, 0.0) + env.alpha * value
        if terminal is not None:
            out = outcome_reward(profile, terminal, mover)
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
            returns = negamax_returns(env.step_rewards, gamma)
            for sample in env.samples:
                sample["return"] = float(returns[sample["ply"]])
            # Zero-sum game value from White's perspective: net components.
            net = {
                "outcome": env.outcome[WHITE] - env.outcome[BLACK],
                **{
                    name: env.components[WHITE].get(name, 0.0) - env.components[BLACK].get(name, 0.0)
                    for name in COMPONENT_NAMES
                },
            }
            g0 = float(sum(net.values()))
            rw = g0
            rb = -g0
            breakdown = {
                "alpha": env.alpha,
                "net": net,
                "white_collected": {"outcome": env.outcome[WHITE], **env.components[WHITE]},
                "black_collected": {"outcome": env.outcome[BLACK], **env.components[BLACK]},
                "value_white": g0,
            }
        else:
            rw = rb = 0.0
            breakdown = {}
        env.record = {
            "run_id": run_id,
            "iteration": iteration,
            "checkpoint_id": checkpoint_id,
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


class Collector:
    """Plays batches of training games: learner vs self / snapshots / baselines."""

    def __init__(
        self,
        cfg: TrainConfig,
        profile: RewardProfile,
        learner_model: TinyChessNet,
        device: torch.device,
        seed: int = 0,
    ):
        self.cfg = cfg
        self.profile = profile
        self.device = device
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.learner_model = learner_model
        self.learner_policy = NetPolicy(learner_model, device)
        self.pool: list[tuple[str, NetPolicy]] = []
        self.baselines = {"random": RandomAgent(), "greedy": GreedyAgent()}
        self._next_game_id = 0
        self._next_policy_id = 0

    def add_snapshot(self, iteration: int) -> None:
        cfg_ref = self.learner_model
        clone = TinyChessNet(
            channels=cfg_ref.channels, blocks=cfg_ref.blocks, action_size=cfg_ref.action_size
        ).to(self.device)
        clone.load_state_dict({k: v.detach().clone() for k, v in cfg_ref.state_dict().items()})
        clone.eval()
        label = f"snapshot-it{iteration}"
        self.pool.append((label, NetPolicy(clone, self.device)))
        while len(self.pool) > self.cfg.pool_size:
            self.pool.pop(0)

    def _new_game_id(self) -> int:
        self._next_game_id += 1
        return self._next_game_id

    def _make_env(self, iteration: int, games_played: int) -> tuple[GameEnv, dict[str, NetPolicy]]:
        cfg = self.cfg
        r = self.rng.random()
        alpha = self.profile.alpha_at(games_played, cfg.shaping_decay_games)
        policies: dict[str, NetPolicy] = {"learner": self.learner_policy}
        learner_color = WHITE if self.rng.random() < 0.5 else BLACK

        if r < cfg.baseline_prob:
            name = "random" if self.rng.random() < 0.5 else "greedy"
            base_slot = AgentSlot(kind=name, label=name, baseline=name)
            learn_slot = AgentSlot(kind="learner", label="learner", policy_id="learner")
            slots = (learn_slot, base_slot) if learner_color == WHITE else (base_slot, learn_slot)
        elif self.pool and r < cfg.baseline_prob + (1.0 - cfg.self_play_prob - cfg.baseline_prob):
            label, policy = self.rng.choice(self.pool)
            pid = f"pool{self._next_policy_id}"
            self._next_policy_id += 1
            policies[pid] = policy
            snap_slot = AgentSlot(kind="snapshot", label=label, policy_id=pid)
            learn_slot = AgentSlot(kind="learner", label="learner", policy_id="learner")
            slots = (learn_slot, snap_slot) if learner_color == WHITE else (snap_slot, learn_slot)
        else:
            learn_slot = AgentSlot(kind="learner", label="learner", policy_id="learner")
            slots = (learn_slot, learn_slot)

        env = GameEnv(
            game_id=self._new_game_id(), white=slots[0], black=slots[1],
            alpha=alpha, profile=self.profile,
        )
        return env, policies

    def collect(
        self,
        target_games: int,
        iteration: int,
        games_played_before: int,
        checkpoint_id: Optional[str],
        run_id: str,
        heartbeat_fn: Optional[Callable[[], None]] = None,
    ) -> tuple[dict[str, np.ndarray], list[dict]]:
        cfg = self.cfg
        n_parallel = max(1, min(cfg.parallel_games, target_games))

        def spawn(gid_seed: int) -> tuple[GameEnv, dict[str, NetPolicy]]:
            # games_played_before + gid_seed approximates the global game count for alpha
            env, pol = self._make_env(iteration, games_played_before + gid_seed)
            return env, pol

        envs: list[Optional[GameEnv]] = []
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
            active = [(i, e) for i, e in enumerate(envs) if e is not None]
            if not active:
                break
            if heartbeat_fn is not None and time.monotonic() - last_hb > 1.0:
                heartbeat_fn()
                last_hb = time.monotonic()

            # Group active games by agent controlling the side to move.
            groups: dict[tuple, list[tuple[int, GameEnv]]] = {}
            for i, env in active:
                slot = env.slot_for_turn()
                if slot.baseline:
                    key = ("baseline", slot.baseline)
                else:
                    key = ("policy", slot.policy_id)
                groups.setdefault(key, []).append((i, env))

            moves_for_env: dict[int, Move] = {}
            learner_samples_by_env: dict[int, dict] = {}

            for key, group in groups.items():
                if key[0] == "baseline":
                    agent = self.baselines[key[1]]
                    for i, env in group:
                        moves_for_env[i] = agent.choose(env.state, self.rng)
                    continue

                policy_id = key[1]
                policy = policies[policy_id]
                states = np.stack([
                    encode_position(env.state.pos, env.state.repetition_count()) for _, env in group
                ])
                masks = np.stack([env.mask for _, env in group])
                actions, logprobs, values = policy.act_batch(states, masks, sample=True, temperature=1.0)
                is_learner = policy_id == "learner"
                for j, (i, env) in enumerate(group):
                    action = int(actions[j])
                    if not env.mask[action]:
                        raise RuntimeError(f"policy chose illegal action {action}")
                    move = index_to_action(action)
                    if move not in env.legal:
                        raise RuntimeError(f"action {action} not in legal moves")
                    moves_for_env[i] = move
                    if is_learner:
                        packed_mask = np.packbits(env.mask.astype(np.uint8)).tobytes()
                        sample = {
                            "state": states[j],
                            "action": action,
                            "logprob": float(logprobs[j]),
                            "value": float(values[j]),
                            "mask": packed_mask,
                            "ply": len(env.step_rewards),
                            "game_id": env.game_id,
                        }
                        env.samples.append(sample)
                        learner_samples_by_env[i] = sample

            # Apply moves; collect finished games; replace finished envs.
            for i, env in active:
                move = moves_for_env[i]
                done = apply_move_to_env(
                    env, move, self.profile, cfg.gamma, run_id, iteration, checkpoint_id
                )
                if done:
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
            return {
                "states": np.zeros((0, 15, 4, 4), dtype=np.float32),
                "actions": np.zeros((0,), dtype=np.int64),
                "logprobs": np.zeros((0,), dtype=np.float32),
                "values": np.zeros((0,), dtype=np.float32),
                "returns": np.zeros((0,), dtype=np.float32),
                "masks": np.zeros((0, ACTION_SIZE // 8), dtype=np.uint8),
            }, finished_games

        samples_out = {
            "states": np.stack([s["state"] for s in all_samples]).astype(np.float32),
            "actions": np.array([s["action"] for s in all_samples], dtype=np.int64),
            "logprobs": np.array([s["logprob"] for s in all_samples], dtype=np.float32),
            "values": np.array([s["value"] for s in all_samples], dtype=np.float32),
            "returns": np.array([s["return"] for s in all_samples], dtype=np.float32),
            "masks": np.stack([np.frombuffer(s["mask"], dtype=np.uint8) for s in all_samples]),
        }
        return samples_out, finished_games


class MatchRunner:
    """Runs arbitrary batched matches between network policies and baselines."""

    def __init__(self, device: torch.device):
        self.device = device
        self.baselines = {
            "random": RandomAgent(),
            "greedy": GreedyAgent(),
            "minimax_d2": MinimaxAgent(2),
            "minimax_d4": MinimaxAgent(4),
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
    ) -> list[dict]:
        if not specs:
            return []
        envs: list[Optional[GameEnv]] = []
        for idx, (white, black) in enumerate(specs):
            envs.append(GameEnv(game_id=idx, white=white, black=black, alpha=0.0, profile=None))
        rng = random.Random(12345)
        completed = 0
        records: list[dict] = []
        while completed < len(envs):
            groups: dict[tuple, list[tuple[int, GameEnv]]] = {}
            for i, env in enumerate(envs):
                if env is None:
                    continue
                slot = env.slot_for_turn()
                key = ("baseline", slot.baseline) if slot.baseline else ("policy", slot.policy_id)
                groups.setdefault(key, []).append((i, env))
            moves_for_env: dict[int, Move] = {}
            for key, group in groups.items():
                if key[0] == "baseline":
                    agent = self.baselines[key[1]]
                    for i, env in group:
                        moves_for_env[i] = agent.choose(env.state, rng)
                else:
                    policy = policies[key[1]]
                    states = np.stack([
                        encode_position(env.state.pos, env.state.repetition_count()) for _, env in group
                    ])
                    masks = np.stack([env.mask for _, env in group])
                    actions, _, _ = policy.act_batch(
                        states, masks, argmax=not stochastic, sample=stochastic, temperature=temperature
                    )
                    for j, (i, env) in enumerate(group):
                        action = int(actions[j])
                        if epsilon > 0.0 and rng.random() < epsilon:
                            legal = [action_index(m) for m in env.legal]
                            action = int(rng.choice(legal))
                        moves_for_env[i] = index_to_action(action)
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


__all__ = ["NetPolicy", "AgentSlot", "GameEnv", "Collector", "MatchRunner", "apply_move_to_env"]
