"""Multi-process rollout collection for 8x8 chess.

The Python-chess environment and reward features are CPU-bound on one core,
while the GPU forward pass is tiny.  This pool keeps one model copy per worker
on CPU, shares weights through POSIX shared memory and collects deterministic
batches in parallel.  PPO updates still happen in the main process on the GPU.
"""

from __future__ import annotations

import atexit
import os
import struct
import uuid
from multiprocessing import get_context
from multiprocessing.shared_memory import SharedMemory
from typing import Optional

import numpy as np
import torch

from ..config import TrainConfig
from ..rewards import RewardProfile
from .network import ChessNet
from .selfplay import Collector, NetPolicy

_HEADER = 16
_WORKER_CFG: Optional[TrainConfig] = None
_WORKER_PROFILE: Optional[RewardProfile] = None
_WORKER_SHM: list[SharedMemory] = []
_WORKER_META: dict = {}
_WORKER_CACHE: dict[int, tuple[int, ChessNet]] = {}
_WORKER_DEVICE = torch.device("cpu")


def _state_meta(model: ChessNet) -> tuple[dict, int]:
    items = []
    offset = 0
    sd = model.state_dict()
    for key in sorted(sd.keys()):
        tensor = sd[key].detach().cpu().contiguous().to(torch.float32)
        n = int(tensor.numel())
        items.append({"key": key, "shape": list(tensor.shape), "offset": offset, "numel": n})
        offset += n
    return {"items": items, "total": offset, "channels": int(model.channels),
            "blocks": int(model.blocks), "action_size": int(model.action_size)}, _HEADER + offset * 4


def _write_state(shm: SharedMemory, meta: dict, model: ChessNet) -> None:
    buf = np.frombuffer(shm.buf, dtype=np.float32, count=meta["total"], offset=_HEADER)
    sd = model.state_dict()
    for item in meta["items"]:
        arr = sd[item["key"]].detach().cpu().to(torch.float32).contiguous().reshape(-1).numpy()
        buf[item["offset"]:item["offset"] + item["numel"]] = arr


def _worker_init(cfg: TrainConfig, profile: RewardProfile, names: list[str], meta: dict, device_name: str) -> None:
    global _WORKER_CFG, _WORKER_PROFILE, _WORKER_SHM, _WORKER_META, _WORKER_DEVICE
    try:
        torch.set_num_threads(1)
    except Exception:
        pass
    _WORKER_DEVICE = torch.device(device_name if device_name.startswith("cuda") and torch.cuda.is_available() else "cpu")
    _WORKER_CFG = cfg
    _WORKER_PROFILE = profile
    _WORKER_META = meta
    _WORKER_SHM = [SharedMemory(name=name, create=False) for name in names]


def _load_slot(slot: int, version: int) -> ChessNet:
    cached = _WORKER_CACHE.get(slot)
    if cached is not None and cached[0] == version:
        return cached[1]
    model = cached[1] if cached is not None else ChessNet(
        channels=_WORKER_META["channels"], blocks=_WORKER_META["blocks"],
        action_size=_WORKER_META["action_size"],
    ).to(_WORKER_DEVICE)
    shm = _WORKER_SHM[slot]
    buf = np.frombuffer(shm.buf, dtype=np.float32, count=_WORKER_META["total"], offset=_HEADER)
    sd = {}
    for item in _WORKER_META["items"]:
        part = buf[item["offset"]:item["offset"] + item["numel"]]
        sd[item["key"]] = torch.from_numpy(part.copy()).reshape(item["shape"])
    model.load_state_dict(sd)
    model.to(_WORKER_DEVICE)
    model.eval()
    _WORKER_CACHE[slot] = (version, model)
    return model


def _worker_collect(task: dict) -> tuple[dict, list[dict], bool]:
    assert _WORKER_CFG is not None and _WORKER_PROFILE is not None
    cfg = _WORKER_CFG
    seed = int(task["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)
    learner_model = _load_slot(0, int(task["learner_version"]))
    col = Collector(cfg, _WORKER_PROFILE, learner_model, _WORKER_DEVICE, seed=seed)
    col.mix = task.get("mix")
    col.pool = []
    for entry in task["pool_entries"]:
        label, slot, version = entry["label"], int(entry["slot"]), int(entry["version"])
        model = _load_slot(slot, version)
        col.pool.append((label, NetPolicy(model, _WORKER_DEVICE)))
    batch, games, aborted = col.collect(
        target_games=int(task["target_games"]),
        iteration=int(task["iteration"]),
        games_played_before=int(task["games_before"]),
        checkpoint_id=task.get("checkpoint_id"),
        run_id=task["run_id"],
        heartbeat_fn=None,
        stop_fn=None,
    )
    return batch, games, aborted


def _concat_batches(batches: list[dict]) -> dict:
    keys = ["states", "actions", "logprobs", "values", "returns", "advantages", "masks"]
    out = {}
    for key in keys:
        parts = [b[key] for b in batches if len(b.get(key, ())) > 0]
        if parts:
            out[key] = np.concatenate(parts, axis=0)
        elif key in ("states",):
            out[key] = np.zeros((0, 20, 8, 8), dtype=np.float32)
        elif key == "actions":
            out[key] = np.zeros((0,), dtype=np.int64)
        elif key == "masks":
            out[key] = np.zeros((0, 20480 // 8), dtype=np.uint8)
        else:
            out[key] = np.zeros((0,), dtype=np.float32)
    return out


class RolloutPool:
    """Manager side of the shared-memory rollout worker pool."""

    def __init__(
        self,
        cfg: TrainConfig,
        profile: RewardProfile,
        model: ChessNet,
        workers: int,
        max_pool: int,
        worker_device: str = "cpu",
    ):
        self.cfg = cfg
        self.workers = max(1, int(workers))
        self.max_pool = max(1, int(max_pool))
        self.worker_device = worker_device
        meta, size = _state_meta(model)
        self.meta = meta
        prefix = uuid.uuid4().hex[:10]
        self.names = [f"tc8_{prefix}_{idx}" for idx in range(1 + self.max_pool)]
        self.shms = [SharedMemory(create=True, size=size, name=name) for name in self.names]
        self.versions = [0] * (1 + self.max_pool)
        self.slot_labels: list[Optional[str]] = [None] * (1 + self.max_pool)
        self.learner_version = 0
        # Initial learner weights so early workers never see an empty block.
        self.sync_learner(model)
        ctx = get_context("spawn")
        self.pool = ctx.Pool(
            processes=self.workers,
            initializer=_worker_init,
            initargs=(cfg, profile, self.names, meta, worker_device),
        )
        self._closed = False
        atexit.register(self.close)

    def sync_learner(self, model: ChessNet) -> int:
        _write_state(self.shms[0], self.meta, model)
        self.versions[0] += 1
        self.learner_version = self.versions[0]
        struct.pack_into("<Q", self.shms[0].buf, 0, self.learner_version)
        return self.learner_version

    def sync_pool(self, policy_models: list[tuple[str, ChessNet]]) -> list[dict]:
        """Publish the current snapshot pool models and return their descriptors."""
        wanted = [(label, model) for label, model in policy_models[: self.max_pool]]
        wanted_labels = {label for label, _ in wanted}
        # Reuse slots whose labels remain in the pool; free slots of evicted labels.
        for slot in range(1, 1 + self.max_pool):
            if self.slot_labels[slot] is not None and self.slot_labels[slot] not in wanted_labels:
                self.slot_labels[slot] = None
        assigned: dict[str, int] = {}
        free_slots = [s for s in range(1, 1 + self.max_pool) if self.slot_labels[s] is None]
        # Existing labels keep their slot.
        for slot in range(1, 1 + self.max_pool):
            label = self.slot_labels[slot]
            if label in wanted_labels:
                assigned[label] = slot
                free_slots = [s for s in free_slots if s != slot]
        entries = []
        for label, model in wanted:
            slot = assigned.get(label)
            if slot is None:
                slot = free_slots.pop(0) if free_slots else 1 + (abs(hash(label)) % self.max_pool)
                _write_state(self.shms[slot], self.meta, model)
                self.versions[slot] += 1
                struct.pack_into("<Q", self.shms[slot].buf, 0, self.versions[slot])
                self.slot_labels[slot] = label
                assigned[label] = slot
            entries.append({"label": label, "slot": slot, "version": self.versions[slot]})
        return entries

    def collect(
        self,
        *,
        iteration: int,
        games_before: int,
        target_games: int,
        checkpoint_id: Optional[str],
        run_id: str,
        pool_entries: list[dict],
        mix: Optional[dict] = None,
    ) -> tuple[dict, list[dict], bool]:
        n_tasks = min(self.workers, max(1, int(target_games)))
        base = int(target_games) // n_tasks
        extra = int(target_games) % n_tasks
        tasks = []
        offset = 0
        for idx in range(n_tasks):
            count = base + (1 if idx < extra else 0)
            if count <= 0:
                continue
            seed = (int(self.cfg.seed) + int(iteration) * 100003 + idx * 7919 + 17) & 0x7FFFFFFF
            tasks.append({
                "iteration": int(iteration),
                "games_before": int(games_before) + offset,
                "target_games": count,
                "checkpoint_id": checkpoint_id,
                "run_id": run_id,
                "seed": seed,
                "learner_version": self.learner_version,
                "pool_entries": pool_entries,
                "mix": mix,
            })
            offset += count
        results = self.pool.map(_worker_collect, tasks)
        batches, games = [], []
        aborted = False
        for batch, chunk_games, chunk_aborted in results:
            batches.append(batch)
            games.extend(chunk_games)
            aborted = aborted or bool(chunk_aborted)
        return _concat_batches(batches), games, aborted

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.pool.close()
            self.pool.join()
        except Exception:
            try:
                self.pool.terminate()
            except Exception:
                pass
        for shm in self.shms:
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except Exception:
                pass


__all__ = ["RolloutPool"]
