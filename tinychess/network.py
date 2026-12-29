"""Policy/value network for Tiny Chess."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoding import ACTION_SIZE, STATE_CHANNELS


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(8, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.relu(x + h)


class TinyChessNet(nn.Module):
    def __init__(self, channels: int = 64, blocks: int = 3, action_size: int = ACTION_SIZE):
        super().__init__()
        self.channels = channels
        self.blocks = blocks
        self.action_size = action_size
        self.stem = nn.Sequential(
            nn.Conv2d(STATE_CHANNELS, channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, channels),
            nn.ReLU(),
        )
        self.trunk = nn.Sequential(*[ResBlock(channels) for _ in range(blocks)])
        # Policy head
        self.policy_conv = nn.Sequential(
            nn.Conv2d(channels, 16, 1, bias=False),
            nn.GroupNorm(4, 16),
            nn.ReLU(),
        )
        self.policy_fc1 = nn.Linear(16 * 16, 256)
        self.policy_fc2 = nn.Linear(256, action_size)
        # Value head
        self.value_conv = nn.Sequential(
            nn.Conv2d(channels, 8, 1, bias=False),
            nn.GroupNorm(4, 8),
            nn.ReLU(),
        )
        self.value_fc1 = nn.Linear(8 * 16, 64)
        self.value_fc2 = nn.Linear(64, 1)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.normal_(self.policy_fc2.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.policy_fc2.bias)
        nn.init.normal_(self.value_fc2.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.value_fc2.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(x)
        h = self.trunk(h)
        p = self.policy_conv(h).flatten(1)
        p = F.relu(self.policy_fc1(p))
        logits = self.policy_fc2(p)
        v = self.value_conv(h).flatten(1)
        v = F.relu(self.value_fc1(v))
        value = self.value_fc2(v).squeeze(-1)
        return logits, value

    def config(self) -> dict:
        return {"channels": self.channels, "blocks": self.blocks, "action_size": self.action_size}


def save_checkpoint(path: str | Path, model: TinyChessNet, extra: Optional[dict] = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": model.state_dict(), "config": model.config(), "extra": extra or {}}
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[TinyChessNet, dict]:
    payload = torch.load(str(path), map_location=device, weights_only=False)
    cfg = payload["config"]
    model = TinyChessNet(channels=cfg["channels"], blocks=cfg["blocks"], action_size=cfg.get("action_size", ACTION_SIZE))
    model.load_state_dict(payload["model"])
    model.to(device)
    model.eval()
    return model, payload.get("extra", {})


__all__ = ["TinyChessNet", "save_checkpoint", "load_checkpoint"]
