"""PPO update for masked policy logits and negamax Monte-Carlo returns."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from .config import TrainConfig
from .network import TinyChessNet


def entropy_coef_at(games_played: int, cfg: TrainConfig) -> float:
    frac = min(max(games_played / max(cfg.entropy_decay_games, 1), 0.0), 1.0)
    return cfg.entropy_start + (cfg.entropy_end - cfg.entropy_start) * frac


def ppo_update(
    model: TinyChessNet,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, np.ndarray],
    cfg: TrainConfig,
    device: torch.device,
    entropy_coef: float,
    advantages: Optional[np.ndarray] = None,
) -> dict:
    n = len(batch["actions"])
    if n == 0:
        return {
            "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0,
            "approx_kl": 0.0, "clip_frac": 0.0, "epochs_run": 0, "samples": 0,
            "grad_norm": 0.0, "return_mean": 0.0, "return_std": 0.0,
            "advantage_mean": 0.0, "advantage_std": 0.0,
            "log_ratio_mean": 0.0, "log_ratio_max_abs": 0.0,
        }

    states = torch.from_numpy(batch["states"]).to(device)
    actions = torch.from_numpy(batch["actions"]).to(device)
    old_logprobs = torch.from_numpy(batch["logprobs"]).to(device)
    returns = torch.from_numpy(batch["returns"]).to(device)
    old_values = torch.from_numpy(batch["values"]).to(device)
    # Keep the legal-action mask packed (uint8, ~8x smaller) and unpack only
    # the current minibatch on device instead of materialising an n x 20480
    # bool tensor on both CPU and GPU for the whole PPO batch.
    masks_packed = torch.from_numpy(np.ascontiguousarray(batch["masks"])).to(device)
    bit_shifts = torch.arange(7, -1, -1, device=device, dtype=torch.uint8)

    raw_advantages = returns - old_values if advantages is None else torch.from_numpy(
        np.asarray(advantages, dtype=np.float32)
    ).to(device)
    # Monitoring uses the unnormalised advantages; normalisation only changes
    # the optimisation signal below.
    advantage_mean = float(raw_advantages.mean().item())
    advantage_std = float(raw_advantages.std(unbiased=False).item()) if n > 1 else 0.0
    advantages = raw_advantages
    if n > 1 and advantages.std().item() > 1e-8:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    model.train()
    rng = np.random.default_rng(cfg.seed + n)
    indices = np.arange(n)
    stats = {
        "policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": [],
        "clip_frac": [], "grad_norm": [], "log_ratio_mean": [],
        "log_ratio_max_abs": [],
    }
    epochs_run = 0

    for epoch in range(cfg.ppo_epochs):
        rng.shuffle(indices)
        epoch_kl = []
        for start in range(0, n, cfg.minibatch_size):
            mb = indices[start:start + cfg.minibatch_size]
            mb_t = torch.from_numpy(mb).to(device)
            logits, values = model(states[mb_t])
            mb_masks = (
                ((masks_packed[mb_t].unsqueeze(-1) >> bit_shifts) & 1)
                .to(torch.bool)
                .flatten(1)[:, : model.action_size]
            )
            masked = logits.masked_fill(~mb_masks, -1e9)
            log_probs_all = F.log_softmax(masked, dim=-1)
            new_logprobs = log_probs_all.gather(1, actions[mb_t, None]).squeeze(1)
            probs = log_probs_all.exp()
            entropy = -(probs * log_probs_all).sum(dim=-1)
            # guard against NaN from 0 * -inf on masked entries (softmax of -1e9 is 0)
            entropy = torch.nan_to_num(entropy, nan=0.0)
            log_ratio = new_logprobs - old_logprobs[mb_t]
            ratio = log_ratio.exp()
            adv = advantages[mb_t]
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = 0.5 * ((values - returns[mb_t]) ** 2).mean()
            entropy_loss = -entropy.mean()
            loss = policy_loss + cfg.value_coef * value_loss + entropy_coef * entropy_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                # Both KL and clip fraction are diagnostics on the *raw* log
                # ratio.  Clipping only changes the surrogate objective below;
                # it never truncates stored log probabilities or the ratio
                # used for KL/clip monitoring.
                approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                clip_frac = ((ratio - 1.0).abs() > cfg.clip_eps).float().mean().item()
                log_ratio_abs = log_ratio.abs()
            stats["policy_loss"].append(float(policy_loss.item()))
            stats["value_loss"].append(float(value_loss.item()))
            stats["entropy"].append(float(entropy.mean().item()))
            stats["approx_kl"].append(float(approx_kl))
            stats["clip_frac"].append(float(clip_frac))
            stats["grad_norm"].append(float(grad_norm.item() if torch.is_tensor(grad_norm) else grad_norm))
            stats["log_ratio_mean"].append(float(log_ratio.mean().item()))
            stats["log_ratio_max_abs"].append(float(log_ratio_abs.max().item()) if len(log_ratio_abs) else 0.0)
            epoch_kl.append(approx_kl)
        epochs_run += 1
        if epoch_kl and float(np.mean(epoch_kl)) > 1.5 * cfg.target_kl:
            break

    model.eval()
    out = {k: float(np.mean(v)) if v else 0.0 for k, v in stats.items()}
    out["epochs_run"] = epochs_run
    out["samples"] = n
    out["return_mean"] = float(returns.mean().item())
    out["return_std"] = float(returns.std(unbiased=False).item()) if n > 1 else 0.0
    out["advantage_mean"] = advantage_mean
    out["advantage_std"] = advantage_std
    return out


__all__ = ["ppo_update", "entropy_coef_at"]
