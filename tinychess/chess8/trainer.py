"""Training orchestrator for standard 8x8 chess: PPO self-play from scratch."""

from __future__ import annotations

import logging
import os
import re
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from ..config import TrainConfig
from ..ppo import entropy_coef_at, ppo_update
from ..rewards import COMPONENT_NAMES, get_profile
from ..storage import Database
from .evaluate import (
    ANCHOR_ORDER, composite_lower_bound, composite_score, evaluate_suite, run_duel,
)
from .human_feedback import analyze_pending_games, run_feedback_update
from .network import ChessNet, load_checkpoint, save_checkpoint
from .rewards import component_names
from .selfplay import Collector, NetPolicy

log = logging.getLogger("tinychess.chess8")


def sanitize_id(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "-", text).strip("-") or "run"


def run_paths(data_dir: str | Path, run_id: str) -> dict[str, Path]:
    root = Path(data_dir) / "runs" / run_id
    return {
        "root": root,
        "checkpoints": root / "checkpoints",
        "resume": root / "resume_state.pt",
        "backups": Path(data_dir) / "backups",
    }


class ChessTrainer:
    def __init__(self, cfg: TrainConfig, run_id: Optional[str] = None, db: Optional[Database] = None, fresh: bool = False):
        self.cfg = cfg
        self.run_id = sanitize_id(run_id or cfg.run_name)
        self.data_dir = Path(cfg.data_dir)
        if not self.data_dir.is_absolute():
            self.data_dir = (Path(__file__).resolve().parents[2] / self.data_dir).resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db = db or Database(self.data_dir / "tinychess.sqlite3")
        self.paths = run_paths(self.data_dir, self.run_id)
        self.paths["checkpoints"].mkdir(parents=True, exist_ok=True)
        self.paths["backups"].mkdir(parents=True, exist_ok=True)
        self.device = torch.device(cfg.device if torch.cuda.is_available() and cfg.device.startswith("cuda") else "cpu")
        self.profile = get_profile(cfg.reward_profile)
        if cfg.reward_overrides:
            from dataclasses import replace
            w = dict(self.profile.weights)
            w.update({k: v for k, v in cfg.reward_overrides.items() if k in w})
            self.profile = replace(
                self.profile,
                weights=w,
                alpha_start=float(cfg.reward_overrides.get("alpha_start", self.profile.alpha_start)),
                alpha_end=float(cfg.reward_overrides.get("alpha_end", self.profile.alpha_end)),
                outcome_weight=float(cfg.reward_overrides.get("outcome_weight", self.profile.outcome_weight)),
            )
        self.stop_requested = False
        self.phase = "idle"
        self.iteration = 0
        self.games_total = 0
        self.current_checkpoint_id: Optional[str] = None
        self.best_score: float = -1.0
        self.best_stable_score: float = -1.0
        self.has_best: bool = False
        self.last_backup_check = 0.0
        self.fresh = fresh

        self.model = ChessNet(channels=cfg.channels, blocks=cfg.blocks).to(self.device)
        self.model.eval()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.learning_rate, weight_decay=1e-4)
        self.collector = Collector(cfg, self.profile, self.model, self.device, seed=cfg.seed)

    # ---------------- setup / resume ----------------
    def setup(self) -> None:
        existing = self.db.get_run(self.run_id)
        latest = self.db.latest_checkpoint(self.run_id) if existing else None
        if existing is None or self.fresh:
            init_extra = None
            init_path = getattr(self.cfg, "init_checkpoint", None)
            if init_path:
                path = Path(init_path)
                if not path.is_absolute():
                    path = Path(__file__).resolve().parents[2] / path
                if not path.exists():
                    raise FileNotFoundError(f"init_checkpoint not found: {path}")
                model, source_extra = load_checkpoint(path, self.device)
                if int(model.channels) != int(self.cfg.channels) or int(model.blocks) != int(self.cfg.blocks):
                    raise ValueError(
                        f"init_checkpoint architecture ({model.channels}/{model.blocks}) does not match "
                        f"config ({self.cfg.channels}/{self.cfg.blocks})"
                    )
                self.model = model
                self.model.eval()
                self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.cfg.learning_rate, weight_decay=1e-4)
                self.collector.set_learner(self.model)
                init_extra = {
                    "init_from": str(path),
                    "init_source_run": source_extra.get("run_id"),
                    "init_source_iteration": source_extra.get("iteration"),
                    "init_source_games": source_extra.get("games_played"),
                }
                log.info("warm-start model weights from %s", path)
            self.db.create_run(
                self.run_id, self.cfg.run_name, self.cfg.to_dict(), self.profile.name,
                notes=f"8x8 chess · reward profile: {self.profile.label}" + (
                    f" · Warmstart von {Path(init_path).name}" if init_path else ""
                ),
            )
            self.db.update_run(self.run_id, status="running")
            self._save_initial_checkpoint(init_extra)
        else:
            log.info("resuming chess run %s", self.run_id)
            self.db.update_run(self.run_id, status="running")
            if latest is not None:
                self.db.truncate_after(self.run_id, int(latest["iteration"]))
                model, _ = load_checkpoint(latest["path"], self.device)
                self.model = model
                self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.cfg.learning_rate, weight_decay=1e-4)
                self.collector.set_learner(self.model)
                self.current_checkpoint_id = latest["id"]
                self.iteration = int(latest["iteration"])
                self.games_total = int(latest["games_played"])
                self.best_score = float(latest.get("metrics", {}).get("eval_composite", self.best_score))
                if self.paths["resume"].exists():
                    try:
                        rs = torch.load(str(self.paths["resume"]), map_location=self.device, weights_only=False)
                        if int(rs.get("iteration", -1)) == self.iteration:
                            self.optimizer.load_state_dict(rs["optimizer"])
                    except Exception as exc:  # pragma: no cover
                        log.warning("could not restore optimizer state: %s", exc)
                # Optimizer.load_state_dict restores the old param_groups (including lr);
                # always enforce the current config so config tweaks take effect on resume.
                for group in self.optimizer.param_groups:
                    group["lr"] = self.cfg.learning_rate
                self._rebuild_pool()
            else:
                self._save_initial_checkpoint()
        last_backup = self.db.get_meta("last_backup_at")
        self.last_backup_check = float(last_backup) if last_backup else 0.0
        for cp in self.db.get_checkpoints(self.run_id):
            if cp.get("is_best"):
                self.has_best = True
                self.best_score = max(self.best_score, float(cp["metrics"].get("eval_composite", 0.0)))
                stored_lb = cp["metrics"].get("eval_composite_lb")
                if stored_lb is not None:
                    self.best_stable_score = max(self.best_stable_score, float(stored_lb))
                else:
                    evals = self.db.get_evals_for_checkpoint(cp["id"])
                    if evals:
                        self.best_stable_score = max(self.best_stable_score, composite_lower_bound(evals))
        if not self.has_best:
            self.best_stable_score = -1.0
        log.info(
            "chess run=%s iteration=%s games=%s device=%s profile=%s best_lb=%.4f",
            self.run_id, self.iteration, self.games_total, self.device, self.profile.name,
            self.best_stable_score,
        )

    def _rebuild_pool(self) -> None:
        cps = [c for c in self.db.get_checkpoints(self.run_id) if c["kind"] in ("periodic", "milestone")]
        cps = cps[-self.cfg.pool_size:]
        for cp in cps:
            try:
                model, _ = load_checkpoint(cp["path"], self.device)
                self.collector.add_snapshot_policy(f"snapshot-it{cp['iteration']}", NetPolicy(model, self.device))
            except Exception as exc:  # pragma: no cover
                log.warning("could not rebuild pool from %s: %s", cp["id"], exc)

    def _save_initial_checkpoint(self, extra_metrics: Optional[dict] = None) -> None:
        cp_id = f"{self.run_id}-init"
        path = self.paths["checkpoints"] / f"{cp_id}.pt"
        extra = {
            "run_id": self.run_id, "iteration": 0, "games_played": 0, "kind": "initial",
            "reward_profile": self.profile.name, "game_type": "chess",
        }
        if extra_metrics:
            extra.update(extra_metrics)
        save_checkpoint(path, self.model, extra)
        metrics = {"reward_profile": self.profile.name, "config": self.cfg.to_dict()}
        if extra_metrics:
            metrics.update(extra_metrics)
        self.db.insert_checkpoint(cp_id, self.run_id, 0, 0, "initial", str(path), metrics)
        self.current_checkpoint_id = cp_id
        self.iteration = 0
        self.games_total = 0

    # ---------------- live helpers ----------------
    def _live(self, status: str, extra: Optional[dict] = None) -> None:
        payload = {
            "run_id": self.run_id,
            "name": self.cfg.run_name,
            "game_type": "chess",
            "reward_profile": self.profile.name,
            "reward_label": self.profile.label,
            "iteration": self.iteration,
            "games_total": self.games_total,
            "device": str(self.device),
            "pid": os.getpid(),
            "phase": self.phase,
        }
        if extra:
            payload.update(extra)
        payload["phase"] = self.phase
        self.db.upsert_live(self.run_id, status, self.iteration, payload)

    def _heartbeat(self) -> None:
        self.db.heartbeat(self.run_id, "running", self.iteration, {
            "run_id": self.run_id, "name": self.cfg.run_name, "game_type": "chess",
            "reward_profile": self.profile.name, "reward_label": self.profile.label,
            "iteration": self.iteration, "games_total": self.games_total,
            "device": str(self.device), "pid": os.getpid(), "phase": self.phase,
        })

    def _wait_if_paused(self) -> None:
        if not self.db.is_paused(self.run_id):
            return
        log.info("training paused")
        self.phase = "paused"
        while self.db.is_paused(self.run_id) and not self.stop_requested:
            self._live("paused")
            time.sleep(1.0)
        if not self.stop_requested:
            log.info("training resumed")
            self.phase = "idle"
            self._live("running")

    # ---------------- checkpoints / evals ----------------
    def _save_checkpoint(self, kind: str, extra_metrics: Optional[dict] = None, suffix: str = "") -> str:
        cp_id = f"{self.run_id}-it{self.iteration:04d}-g{self.games_total:06d}{suffix}"
        path = self.paths["checkpoints"] / f"{cp_id}.pt"
        save_checkpoint(path, self.model, {
            "run_id": self.run_id, "iteration": self.iteration, "games_played": self.games_total,
            "kind": kind, "reward_profile": self.profile.name, "game_type": "chess",
        })
        metrics = {"reward_profile": self.profile.name}
        if extra_metrics:
            metrics.update(extra_metrics)
        self.db.insert_checkpoint(cp_id, self.run_id, self.iteration, self.games_total, kind, str(path), metrics)
        self.current_checkpoint_id = cp_id
        torch.save({
            "iteration": self.iteration,
            "games_total": self.games_total,
            "optimizer": self.optimizer.state_dict(),
            "checkpoint_id": cp_id,
        }, str(self.paths["resume"]) + ".tmp")
        os.replace(str(self.paths["resume"]) + ".tmp", str(self.paths["resume"]))
        return cp_id

    def _run_evaluations(self, cp_id: str, include_minimax3: bool) -> list[dict]:
        self.phase = "eval"
        self._live("eval", {"evaluating_checkpoint": cp_id, "include_minimax3": include_minimax3})
        evals = evaluate_suite(
            self.db, self.model, self.cfg, self.run_id, cp_id, self.iteration, self.device,
            include_minimax3=include_minimax3, stop_fn=lambda: self.stop_requested,
        )
        if self.stop_requested:
            self.phase = "idle"
            return []
        summary_list = [
            {"opponent": e["opponent"], "score": round(e["score"], 4), "games": e["games"]}
            for e in evals
        ]
        full = all(any(e["opponent"] == a for e in evals) for a in ANCHOR_ORDER)
        updates: dict = {"eval_summary": summary_list}
        if full:
            score = composite_score(evals)
            lower = composite_lower_bound(evals)
            total_games = sum(int(e.get("games", 0)) for e in evals)
            updates["eval_composite"] = round(score, 6)
            updates["eval_composite_lb"] = round(lower, 6)
            if total_games >= int(self.cfg.eval_best_min_games):
                if not self.has_best:
                    self.has_best = True
                    self.best_score = score
                    self.best_stable_score = lower
                    self.db.mark_best(cp_id, self.run_id)
                elif lower > self.best_stable_score + self.cfg.eval_best_margin:
                    self.best_score = max(self.best_score, score)
                    self.best_stable_score = lower
                    self.db.mark_best(cp_id, self.run_id)
        self.db.update_checkpoint_metrics(cp_id, updates)
        self.phase = "idle"
        return evals

    def _process_human_feedback(self) -> None:
        """Analyse pending human games and apply bounded supervised updates."""
        if not getattr(self.cfg, "human_feedback_enabled", True):
            return
        if self.stop_requested:
            return
        pending = [g for g in self.db.get_pending_human_games(None) if g.get("game_type", "chess") == "chess"]
        ready = self.db.get_human_games_ready_for_training(self.run_id)
        if not pending and not ready:
            return
        self.phase = "human_feedback"
        self._live("running", {"phase": "human_feedback", "human_feedback_pending": len(pending)})
        try:
            if pending:
                # Only 8x8 chess games use Stockfish reference analysis.
                chess_pending = [g for g in pending if g.get("game_type", "chess") == "chess"]
                if chess_pending:
                    analyze_pending_games(self.db, self.run_id, self.cfg, heartbeat_fn=self._heartbeat)
                ready = self.db.get_human_games_ready_for_training(self.run_id)
            if ready and not self.stop_requested:
                for game in ready:
                    if self.stop_requested:
                        break
                    if game.get("game_type", "chess") != "chess":
                        continue
                    summary = self.db.human_feedback_summary(self.run_id)
                    self._heartbeat()
                    try:
                        result = run_feedback_update(
                            self.model, self.cfg, self.device, self.db, self.run_id, game,
                            iteration=self.iteration, checkpoint_id=self.current_checkpoint_id,
                            tag_counts=summary.get("tags") or {},
                        )
                    except Exception as exc:  # pragma: no cover
                        log.exception("human feedback update failed for game %s", game.get("id"))
                        self.db.update_human_game(int(game["id"]), status="error", training={"error": str(exc)})
                        continue
                    if result.get("update_id"):
                        upd = result
                        cp_id = self._save_checkpoint(
                            "feedback",
                            {
                                "human_feedback": {
                                    k: upd.get(k) for k in (
                                        "update_id", "train_positions", "holdout_positions", "steps",
                                        "loss_before", "loss_after", "train_top1_before", "train_top1_after",
                                        "holdout_loss_before", "holdout_loss_after",
                                        "holdout_top1_before", "holdout_top1_after", "rolled_back",
                                    )
                                },
                                "game_id": game.get("id"),
                            },
                            suffix=f"-fb{upd['update_id']}",
                        )
                        self.db.update_human_game(
                            int(game["id"]), training={"checkpoint_id": cp_id, "update_id": upd["update_id"]},
                        )
                        log.info("human feedback checkpoint %s saved", cp_id)
        finally:
            self.phase = "idle"
            self._live("running", {"phase": "idle"})

    def _process_duels(self) -> None:
        pending = self.db.get_pending_duels(self.run_id)
        if not pending:
            return
        self.phase = "duel"
        for duel in pending:
            if not self.db.claim_duel(duel["id"]):
                continue
            self._live("duel", {"duel_id": duel["id"]})
            try:
                cp_a = self.db.get_checkpoint(duel["checkpoint_a"])
                cp_b = self.db.get_checkpoint(duel["checkpoint_b"])
                if not cp_a or not cp_b:
                    raise ValueError("checkpoint not found")
                model_a, _ = load_checkpoint(cp_a["path"], self.device)
                model_b, _ = load_checkpoint(cp_b["path"], self.device)
                summary = run_duel(
                    model_a, cp_a["id"], model_b, cp_b["id"], int(duel["games"]), self.device,
                    max_plies=int(self.cfg.max_plies or 0), stop_fn=lambda: self.stop_requested,
                )
                if summary is None:
                    self.db.complete_duel(duel["id"], {"error": "Training gestoppt."}, "error")
                    break
                result = {
                    "games": summary["games"], "wins": summary["wins"], "draws": summary["draws"],
                    "losses": summary["losses"], "score": summary["score"], "elo": summary["elo"],
                    "avg_plies": summary["avg_plies"], "by_color": summary["by_color"],
                    "label_a": cp_a["id"], "label_b": cp_b["id"],
                }
                self.db.complete_duel(duel["id"], result, "done")
                log.info("duel %s done: %s vs %s score=%.3f", duel["id"], cp_a["id"], cp_b["id"], summary["score"])
            except Exception as exc:
                log.exception("duel %s failed", duel["id"])
                self.db.complete_duel(duel["id"], {"error": str(exc)}, "error")
        self.phase = "idle"

    def _maybe_backup(self) -> None:
        if time.time() - self.last_backup_check < self.cfg.backup_every_hours * 3600:
            return
        try:
            dest = self.db.backup(self.paths["backups"])
            log.info("database backup written to %s", dest)
        except Exception as exc:  # pragma: no cover
            log.warning("backup failed: %s", exc)
        self.last_backup_check = time.time()

    # ---------------- main loop ----------------
    def run(self) -> None:
        cfg = self.cfg
        self.setup()
        torch.set_num_threads(2)
        while not self.stop_requested:
            if cfg.max_iterations and self.iteration >= cfg.max_iterations:
                log.info("max_iterations reached")
                break
            self._wait_if_paused()
            if self.stop_requested:
                break
            self._process_duels()
            self._wait_if_paused()
            if self.stop_requested:
                break
            self._process_human_feedback()
            self._wait_if_paused()
            if self.stop_requested:
                break

            next_iteration = self.iteration + 1
            games_before = self.games_total
            t0 = time.time()
            self.phase = "collect"
            self._live("running", {"games_before": games_before})
            log.info("iteration %d: collecting %d games (total %d)", next_iteration, cfg.games_per_iter, games_before)

            batch, games, aborted = self.collector.collect(
                target_games=cfg.games_per_iter,
                iteration=next_iteration,
                games_played_before=games_before,
                checkpoint_id=self.current_checkpoint_id,
                run_id=self.run_id,
                heartbeat_fn=self._heartbeat,
                stop_fn=lambda: self.stop_requested,
            )
            if aborted:
                log.info("collection aborted by stop request")
                break
            self.iteration = next_iteration
            t_collect = time.time() - t0
            self.games_total += len(games)
            n_games = len(games)
            self.db.insert_games(games)

            self.phase = "update"
            self._live("running", {"games_total": self.games_total})
            ent_coef = entropy_coef_at(self.games_total, cfg)
            ppo_stats = ppo_update(self.model, self.optimizer, batch, cfg, self.device, ent_coef)
            t_total = max(time.time() - t0, 1e-6)
            alpha_used = self.profile.alpha_at(self.games_total, cfg.shaping_decay_games)

            white_wins = sum(1 for g in games if g["result"] == "1-0")
            draws = sum(1 for g in games if g["result"] == "1/2-1/2")
            black_wins = n_games - white_wins - draws
            avg_plies = float(np.mean([g["plies"] for g in games])) if games else 0.0
            reward_names = component_names(self.profile)
            comp_sums = {name: 0.0 for name in (*reward_names, "outcome")}
            for g in games:
                bd = g.get("reward_breakdown") or {}
                comp = bd.get("net", {})
                for name in comp_sums:
                    comp_sums[name] += float(comp.get(name, 0.0))
            denom = max(n_games, 1)
            comp_means = {name: comp_sums[name] / denom for name in comp_sums}
            reward_mean = float(np.mean([g["reward_white"] for g in games])) if games else 0.0

            iter_metrics = {
                "iteration": self.iteration,
                "ts": time.time(),
                "games_total": self.games_total,
                "games_in_iter": n_games,
                "games_per_sec": n_games / t_total,
                "duration_s": t_total,
                "learning_rate": cfg.learning_rate,
                "policy_loss": ppo_stats["policy_loss"],
                "value_loss": ppo_stats["value_loss"],
                "entropy": ppo_stats["entropy"],
                "approx_kl": ppo_stats["approx_kl"],
                "clip_frac": ppo_stats["clip_frac"],
                "shaping_alpha": alpha_used,
                "reward_mean": reward_mean,
                "reward_outcome": comp_means["outcome"],
                "reward_capture": comp_means.get("capture", 0.0),
                "reward_promotion": comp_means.get("promotion", 0.0),
                "reward_check": comp_means.get("check", 0.0),
                "reward_center": comp_means.get("center", 0.0),
                "reward_advance": comp_means.get("advance", 0.0),
                "reward_repeat": comp_means.get("repeat", 0.0),
                "white_win_rate": white_wins / max(n_games, 1),
                "draw_rate": draws / max(n_games, 1),
                "black_win_rate": black_wins / max(n_games, 1),
                "avg_plies": avg_plies,
                "extra": {
                    "entropy_coef": ent_coef, "samples": ppo_stats["samples"],
                    "epochs_run": ppo_stats["epochs_run"], "collect_s": t_collect,
                    "update_s": t_total - t_collect, "alpha_used": alpha_used,
                    "ppo_batch_actions": int(len(batch["actions"])),
                    "update_games": n_games,
                    "reward_components": {
                        name: round(value, 6) for name, value in comp_means.items() if name != "outcome"
                    },
                    "reward_outcome_mean": round(comp_means["outcome"], 6),
                },
            }

            crossed = [m for m in cfg.milestone_games if games_before < m <= self.games_total]
            finishing = bool(cfg.max_iterations and self.iteration >= cfg.max_iterations) or self.stop_requested
            should_save = (
                bool(crossed) or self.iteration == 1 or self.iteration % cfg.checkpoint_every_iters == 0
                or finishing or self.db.is_paused(self.run_id)
            )
            cp_id = self.current_checkpoint_id
            kind = "none"
            eval_summaries: list[dict] = []
            if should_save:
                kind = "milestone" if crossed else "periodic"
                cp_metrics = dict(iter_metrics)
                cp_metrics["milestones"] = crossed
                cp_id = self._save_checkpoint(kind, cp_metrics)
                self.collector.add_snapshot(self.iteration)
                do_eval = (self.iteration == 1 or self.iteration % cfg.eval_every_iters == 0 or bool(crossed))
                include_d3 = (self.iteration == 1 or self.iteration % cfg.eval_minimax_interval == 0 or bool(crossed))
                if do_eval and not self.stop_requested and not self.db.is_paused(self.run_id):
                    eval_summaries = self._run_evaluations(cp_id, include_minimax3=include_d3)
                    if eval_summaries:
                        iter_metrics["extra"]["evals"] = [
                            {"opponent": e["opponent"], "score": round(e["score"], 4), "games": e["games"]}
                            for e in eval_summaries
                        ]
            self.db.insert_metric(self.run_id, iter_metrics)

            best_cp = None
            for cp in self.db.get_checkpoints(self.run_id):
                if cp.get("is_best"):
                    best_cp = cp["id"]
            if should_save:
                pruned = self.db.prune_checkpoints(self.run_id, stage_iters=100)
                if pruned:
                    log.info("retention: archived %d old checkpoint files", pruned)
            self.phase = "idle"
            self._live("running", {
                "games_total": self.games_total,
                "last_iter": {
                    "iteration": self.iteration, "games_in_iter": n_games,
                    "games_per_sec": round(n_games / t_total, 2),
                    "avg_plies": round(avg_plies, 1),
                    "white_win_rate": round(white_wins / max(n_games, 1), 4),
                    "draw_rate": round(draws / max(n_games, 1), 4),
                    "black_win_rate": round(black_wins / max(n_games, 1), 4),
                    "reward_mean": round(reward_mean, 4),
                    "eval": [{"opponent": e["opponent"], "score": round(e["score"], 4)} for e in eval_summaries],
                },
                "best_checkpoint": best_cp,
            })
            self._maybe_backup()
            log.info(
                "iteration %d done: games=%d (%.1f games/s, %.1f plies) W/D/B=%.2f/%.2f/%.2f reward=%.3f "
                "pi=%.4f v=%.4f H=%.3f kl=%.4f eval=%s",
                self.iteration, self.games_total, n_games / t_total, avg_plies,
                white_wins / max(n_games, 1), draws / max(n_games, 1), black_wins / max(n_games, 1),
                reward_mean, ppo_stats["policy_loss"], ppo_stats["value_loss"], ppo_stats["entropy"],
                ppo_stats["approx_kl"],
                {e["opponent"]: round(e["score"], 3) for e in eval_summaries},
            )

        self.db.update_run(self.run_id, status="stopped")
        self._live("stopped")
        log.info("training stopped at iteration %d, games %d", self.iteration, self.games_total)

    def request_stop(self, *_args) -> None:
        log.info("stop requested")
        self.stop_requested = True


__all__ = ["ChessTrainer", "run_paths", "sanitize_id"]
