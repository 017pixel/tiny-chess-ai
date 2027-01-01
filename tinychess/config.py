"""Configuration for Tiny Chess training and evaluation."""

from __future__ import annotations

from dataclasses import dataclass, asdict, field
from pathlib import Path
import json
from typing import Any


@dataclass
class TrainConfig:
    # Run
    run_name: str = "classic-run"
    game_type: str = "tiny"  # tiny (4x4) or chess (8x8 standard chess)
    reward_profile: str = "classic"
    seed: int = 42
    device: str = "cuda"
    data_dir: str = "data"
    # Game generation
    parallel_games: int = 64
    games_per_iter: int = 256
    # Optional multi-process rollout workers (0 = inline single-process collector)
    rollout_workers: int = 0
    rollout_device: str = "auto"  # auto follows device, or explicit cpu/cuda
    max_iterations: int = 0  # 0 = run until stopped
    max_plies: int = 0  # 0 = variant default (4x4: 200, chess: unlimited unless configured)
    # Opponents
    pool_size: int = 8
    self_play_prob: float = 0.25
    baseline_prob: float = 0.15
    curriculum_enabled: bool = False
    # Matched research protocol: regular opening pairs (same start position,
    # colours swapped) vs adaptive tactical-start curriculum. Both are off by
    # default and never change existing/live configurations.
    regular_opening_pairs_enabled: bool = False
    tactical_curriculum_enabled: bool = False
    tactical_curriculum_data: str | None = None
    tactical_curriculum_dev_data: str | None = None
    tactical_curriculum_fraction: float = 0.30
    tactical_curriculum_dev_every_iters: int = 25
    tactical_curriculum_dev_size: int = 64
    # PPO
    learning_rate: float = 3e-4
    ppo_epochs: int = 4
    minibatch_size: int = 512
    clip_eps: float = 0.2
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.04
    gamma: float = 1.0
    # 8x8 chess credit assignment extension. 0.0 keeps the legacy exact
    # Monte-Carlo negamax returns used by 4x4 and existing 8x8 runs.
    gae_lambda: float = 0.0
    bootstrap_truncation: bool = False
    entropy_start: float = 0.03
    entropy_end: float = 0.005
    entropy_decay_games: int = 50_000
    shaping_decay_games: int = 50_000
    # Evaluation
    eval_every_iters: int = 8
    eval_games_random: int = 200
    eval_games_greedy: int = 200
    eval_games_minimax2: int = 100
    eval_games_minimax4: int = 40
    eval_minimax_interval: int = 24
    # Human-vs-checkpoint feedback (8x8): bounded supervised update on verified
    # better moves from saved human games, with a deterministic holdout split.
    human_feedback_enabled: bool = True
    human_feedback_depth: int = 8
    human_feedback_time_limit: float = 0.08
    human_feedback_holdout_every: int = 5
    human_feedback_lr: float = 0.0008
    human_feedback_steps: int = 6
    human_feedback_weight: float = 1.0
    human_feedback_max_positions: int = 64
    # Stable best-checkpoint selection (conservative lower bound, not single noisy eval)
    eval_best_margin: float = 0.005
    eval_best_min_games: int = 30
    # Checkpoints / data
    checkpoint_every_iters: int = 4
    milestone_games: list[int] = field(default_factory=lambda: [1_000, 5_000, 10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000])
    backup_every_hours: float = 24.0
    # Network
    channels: int = 64
    blocks: int = 3
    # Optional warm start for versioned experiments. The source checkpoint is
    # read-only and never removed or overwritten.
    init_checkpoint: str | None = None
    # Reward override (optional)
    reward_overrides: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "TrainConfig":
        data = json.loads(Path(path).read_text())
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in valid})

    @classmethod
    def from_dict(cls, data: dict) -> "TrainConfig":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in valid})


def default_config_path() -> Path:
    return Path(__file__).resolve().parent.parent / "configs" / "primary.json"


__all__ = ["TrainConfig", "default_config_path"]
