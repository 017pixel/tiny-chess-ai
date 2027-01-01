"""FastAPI backend for the Tiny Chess live dashboard."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import time
from pathlib import Path
from typing import Optional

import chess as pychess
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..config import TrainConfig
from .. import services
from ..evaluate import ANCHOR_LABELS, ANCHOR_ORDER, ANCHOR_WEIGHTS
from ..chess8.evaluate import (
    ANCHOR_LABELS as CHESS_ANCHOR_LABELS,
    ANCHOR_ORDER as CHESS_ANCHOR_ORDER,
    ANCHOR_WEIGHTS as CHESS_ANCHOR_WEIGHTS,
)
from ..rewards import PROFILES, get_profile
from ..rules import (
    BLACK, WHITE, board_to_strings, in_check, initial_position, legal_moves,
    move_to_uci, new_game, parse_uci, replay,
)
from ..storage import Database

STATIC_DIR = Path(__file__).resolve().parent / "static"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
HEARTBEAT_ALIVE_S = 12.0
LIVE_EVAL_GRACE_S = 45.0


def _project_data_dir() -> Path:
    env = os.environ.get("TINYCHESS_DATA_DIR")
    if env:
        return Path(env).resolve()
    return (Path(__file__).resolve().parents[2] / "data").resolve()


def _san(sq_from: int, sq_to: int, promo, piece, captured, check: bool, mate: bool) -> str:
    from ..rules import BISHOP, KNIGHT, PAWN, QUEEN, ROOK, square_name
    letters = {PAWN: "", KNIGHT: "N", ROOK: "R", QUEEN: "Q", BISHOP: "B"}
    letter = letters.get(abs(piece), "")
    origin = square_name(sq_from)
    dest = square_name(sq_to)
    text = ""
    if abs(piece) == PAWN:
        if captured:
            text += origin[0] + "x"
        text += dest
        if promo:
            text += "=" + {QUEEN: "Q", ROOK: "R", KNIGHT: "N", BISHOP: "B"}[promo]
    else:
        text += letter
        text += ("x" if captured else "") + dest
    if mate:
        text += "#"
    elif check:
        text += "+"
    return text


def _checkpoint_light(cp: dict) -> dict:
    m = cp.get("metrics", {})
    return {
        "id": cp["id"], "iteration": cp["iteration"], "games_played": cp["games_played"],
        "kind": cp["kind"], "created_at": cp["created_at"], "is_best": bool(cp.get("is_best")),
        "eval_composite": m.get("eval_composite"),
        "eval_summary": m.get("eval_summary"),
        "milestones": m.get("milestones", []),
        "reward_profile": m.get("reward_profile"),
        "shaping_alpha": m.get("shaping_alpha"),
    }


def _game_type_of(run: Optional[dict]) -> str:
    if not run:
        return "tiny"
    cfg = run.get("config") or {}
    gtype = cfg.get("game_type") or "tiny"
    return "chess" if gtype == "chess" else "tiny"


def _anchors_for(game_type: str) -> list[dict]:
    if game_type == "chess":
        return [
            {"id": a, "label": CHESS_ANCHOR_LABELS[a], "weight": CHESS_ANCHOR_WEIGHTS[a]}
            for a in CHESS_ANCHOR_ORDER
        ]
    return [
        {"id": a, "label": ANCHOR_LABELS[a], "weight": ANCHOR_WEIGHTS[a]}
        for a in ANCHOR_ORDER
    ]


def _metric_public(m: dict) -> dict:
    extra = m.get("extra") or {}
    components = {}
    if isinstance(extra.get("reward_components"), dict):
        components.update({str(k): float(v or 0.0) for k, v in extra["reward_components"].items()})
    for key, value in m.items():
        if not str(key).startswith("reward_") or key == "reward_mean":
            continue
        name = str(key)[len("reward_"):]
        if value is not None:
            components[name] = float(value)
    if "outcome" not in components and m.get("reward_outcome") is not None:
        components["outcome"] = float(m["reward_outcome"])
    return {
        "iteration": m.get("iteration"), "ts": m.get("ts"), "games_total": m.get("games_total"),
        "games_in_iter": m.get("games_in_iter"), "games_per_sec": m.get("games_per_sec"),
        "duration_s": m.get("duration_s"), "learning_rate": m.get("learning_rate"),
        "policy_loss": m.get("policy_loss"), "value_loss": m.get("value_loss"),
        "entropy": m.get("entropy"), "approx_kl": m.get("approx_kl"),
        "clip_frac": m.get("clip_frac"), "shaping_alpha": m.get("shaping_alpha"),
        "reward_mean": m.get("reward_mean"), "reward_outcome": m.get("reward_outcome"),
        "reward_capture": m.get("reward_capture"), "reward_promotion": m.get("reward_promotion"),
        "reward_check": m.get("reward_check"), "reward_center": m.get("reward_center"),
        "reward_advance": m.get("reward_advance"), "reward_repeat": m.get("reward_repeat"),
        "reward_components": components,
        "white_win_rate": m.get("white_win_rate"), "draw_rate": m.get("draw_rate"),
        "black_win_rate": m.get("black_win_rate"), "avg_plies": m.get("avg_plies"),
        "extra": extra,
    }


def _eval_public(e: dict) -> dict:
    detail = e.get("detail") or {}
    return {
        "checkpoint_id": e.get("checkpoint_id"), "iteration": e.get("iteration"),
        "opponent": e.get("opponent"), "label": ANCHOR_LABELS.get(e.get("opponent"), e.get("opponent")),
        "games": e.get("games"), "wins": e.get("wins"), "draws": e.get("draws"),
        "losses": e.get("losses"), "score": e.get("score"), "elo": e.get("elo"),
        "ci_low": e.get("ci_low"), "ci_high": e.get("ci_high"), "avg_plies": e.get("avg_plies"),
        "by_color": detail.get("by_color"),
        "ply_cap_rate": detail.get("ply_cap_rate"),
        "checkmate_rate": detail.get("checkmate_rate"),
        "terminations": detail.get("terminations"),
        "paired_ci_low": detail.get("paired_ci_low"),
        "paired_ci_high": detail.get("paired_ci_high"),
        "elo_ci_low": detail.get("elo_low"),
        "elo_ci_high": detail.get("elo_high"),
        "openings": detail.get("opening_count"),
        "elo_note": "relativ zu diesem Anker, kein absoluter Elo-Wert",
        "created_at": e.get("created_at"),
    }


def _live_status(run: Optional[dict], live: Optional[dict], paused: bool) -> dict:
    now = time.time()
    heartbeat = live["heartbeat"] if live else None
    age = (now - heartbeat) if heartbeat is not None else None
    status = live["status"] if live else (run["status"] if run else "none")
    grace = 240.0 if status in ("eval", "duel") else HEARTBEAT_ALIVE_S
    alive = bool(age is not None and age <= grace and status in ("running", "eval", "duel"))
    if run and run["status"] == "stopped":
        display = "stopped"
    elif paused and alive:
        display = "paused"
    elif status == "eval" and alive:
        display = "eval"
    elif status == "duel" and alive:
        display = "duel"
    elif alive:
        display = "running"
    elif paused and run and run["status"] == "running":
        # paused and waiting for a sleeping trainer: heartbeat can age a little in long eval
        display = "paused"
    elif run and run["status"] == "stopped":
        display = "stopped"
    elif age is not None and age <= 90:
        display = "starting" if status in ("running", "paused") else status
    else:
        display = "offline"
    return {
        "status": display,
        "raw_status": status,
        "heartbeat": heartbeat,
        "heartbeat_age_s": round(age, 2) if age is not None else None,
        "alive": alive,
        "paused": paused,
        "iteration": live["iteration"] if live else None,
        "payload": live.get("payload", {}) if live else {},
    }


class DuelRequest(BaseModel):
    run_id: str
    checkpoint_a: str
    checkpoint_b: str
    games: int = 100


class PlayNewRequest(BaseModel):
    run_id: str
    checkpoint_id: str
    human_color: int = 0
    style: str = "best"


class PlayMoveRequest(BaseModel):
    session_id: str
    uci: str


class PlaySessionRequest(BaseModel):
    session_id: str


def _downsample(items: list, max_items: int) -> list:
    n = len(items)
    if n <= max_items:
        return items
    idxs = sorted({round(i * (n - 1) / (max_items - 1)) for i in range(max_items)})
    return [items[i] for i in idxs]


def _compare_defaults(checkpoints: list[dict]) -> dict:
    """Earliest evaluated version (A) and the best / latest evaluated version (B)."""
    if not checkpoints:
        return {"a": None, "b": None}
    evaluated = [c for c in checkpoints if c.get("metrics", {}).get("eval_summary")]
    a = evaluated[0] if evaluated else checkpoints[0]
    best = next((c for c in reversed(checkpoints) if c.get("is_best")), None)
    candidates = []
    if best is not None:
        candidates.append(best)
    candidates.extend(reversed(evaluated))
    candidates.extend(reversed(checkpoints))
    b = next((c for c in candidates if c["id"] != a["id"]), None)
    return {"a": _checkpoint_light(a), "b": _checkpoint_light(b) if b else None}


def _play_terminal_info(terminal, human_color: int):
    if terminal is None:
        return None
    if terminal.result == "1/2-1/2":
        status = "draw"
        human_won = None
    elif terminal.winner == int(human_color):
        status = "win"
        human_won = True
    else:
        status = "loss"
        human_won = False
    return {"status": status, "human_won": human_won}


def create_app(data_dir: str | Path | None = None, db: Optional[Database] = None) -> FastAPI:
    data_path = Path(data_dir).resolve() if data_dir else _project_data_dir()
    data_path.mkdir(parents=True, exist_ok=True)
    database = db or Database(data_path / "tinychess.sqlite3")

    app = FastAPI(title="Tiny Chess AI", docs_url="/api/docs", redoc_url=None)
    app.state.db = database
    app.state.data_dir = data_path

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    def _restore_chess_fens(moves_u: list[str]) -> Optional[list[str]]:
        board = pychess.Board()
        fens = [board.fen()]
        for uci in moves_u:
            try:
                move = pychess.Move.from_uci(uci)
            except ValueError:
                return None
            if not board.is_legal(move):
                return None
            board.push(move)
            fens.append(board.fen())
        return fens

    def _restore_tiny_states(moves_u: list[str]) -> Optional[list[list[str]]]:
        from ..rules import replay as tiny_replay
        try:
            states = []
            for i in range(len(moves_u) + 1):
                game, _ = tiny_replay(moves_u[:i])
                states.append(board_to_strings(game.pos.board))
            return states
        except Exception:
            return None

    def _ensure_finished_human_game(run: dict, session: dict, moves_u: list[str], game_type: str):
        """Persist a finished human-vs-checkpoint game (idempotent)."""
        human_color = int(session["human_color"])
        if game_type == "chess":
            from ..chess8.rules import replay as chess_replay
            try:
                _, terminal = chess_replay(moves_u)
            except Exception:
                return None
            if terminal is None:
                return None
            existing = database.get_human_game_by_session(session["id"])
            if existing and existing["result"] == terminal.result and existing["moves"] == list(moves_u):
                return existing
            fens = _restore_chess_fens(moves_u) or []
            human_won = None if terminal.winner is None else bool(terminal.winner == human_color)
            gid = database.save_human_game(
                session["id"], run["id"], "chess", session["checkpoint_id"], human_color, session["style"],
                moves_u, fens, terminal.result, terminal.reason, human_won,
            )
            return database.get_human_game(gid)
        # 4x4 games have no Stockfish feedback path while their trainers are
        # stopped; keep the complete game visibly stored.
        existing = database.get_human_game_by_session(session["id"])
        if existing and existing["moves"] == list(moves_u):
            return existing
        try:
            _, _, _, terminal = _play_replay(moves_u, human_color)
        except Exception:
            return None
        if terminal is None:
            return None
        states = _restore_tiny_states(moves_u) or []
        human_won = None if terminal.winner is None else bool(terminal.winner == human_color)
        gid = database.save_human_game(
            session["id"], run["id"], "tiny", session["checkpoint_id"], human_color, session["style"],
            moves_u, states, terminal.result, terminal.reason, human_won,
        )
        database.update_human_game(
            gid, status="stored",
            analysis={"engine": None, "note": "4x4-Partie vollständig gespeichert; Analyse erst mit aktivem 4x4-Lauf."},
        )
        return database.get_human_game(gid)

    def _backfill_finished_play_sessions() -> None:
        """Import completed historical play sessions once, preserving all data."""
        try:
            with database.connect() as conn:
                rows = conn.execute(
                    "SELECT id FROM play_sessions WHERE moves != '' ORDER BY updated_at ASC"
                ).fetchall()
            for row in rows:
                try:
                    sid = row["id"]
                    if database.get_human_game_by_session(sid):
                        continue
                    session = database.get_play_session(sid)
                    if not session:
                        continue
                    run = database.get_run(session["run_id"])
                    if not run:
                        continue
                    moves_u = session["moves"].split() if session["moves"] else []
                    _ensure_finished_human_game(run, session, moves_u, _game_type_of(run))
                except Exception:
                    continue
        except Exception:
            pass

    def _run_or_default(run_id: Optional[str]) -> Optional[dict]:
        if run_id:
            run = database.get_run(run_id)
            if not run:
                raise HTTPException(404, f"run not found: {run_id}")
            return run
        runs = database.list_runs()
        if not runs:
            return None
        # prefer run with live status, else most recently created
        active = database.get_active_run()
        if active:
            for r in runs:
                if r["id"] == active:
                    return r
        return runs[0]

    def build_live(run_id: Optional[str] = None) -> dict:
        run = _run_or_default(run_id)
        now = time.time()
        result: dict = {
            "server_time": now,
            "run": None, "live": _live_status(None, None, False),
            "metrics": [], "latest_metric": None, "evals": [], "eval_history": [],
            "best_checkpoint": None, "latest_checkpoint": None, "compare_defaults": {"a": None, "b": None},
            "progress": [], "checkpoints_total": 0,
            "showcase": [], "reward_profile": None, "solver": None,
            "human_feedback": None, "stockfish": False,
            "db": database.stats(), "profiles": [], "anchors": [
                {"id": a, "label": ANCHOR_LABELS[a]} for a in ANCHOR_ORDER
            ],
            "public_url": os.environ.get("TINYCHESS_PUBLIC_URL"),
        }
        if run is None:
            result["runs"] = []
            return result
        rid = run["id"]
        game_type = _game_type_of(run)
        anchor_defs = _anchors_for(game_type)
        anchor_order = [a["id"] for a in anchor_defs]
        live = database.get_live(rid)
        paused = database.is_paused(rid)
        latest = database.latest_metric(rid)
        latest_cp = database.latest_checkpoint(rid)
        best_cp = database.best_checkpoint(rid)
        first_eval_cp = database.first_evaluated_checkpoint(rid)
        latest_full_cp = database.latest_full_eval_checkpoint(rid)
        checkpoints_total = database.count_checkpoints(rid)
        full_cp = best_cp or latest_full_cp
        if full_cp is not None:
            evals = database.get_evals_for_checkpoint(full_cp["id"])
        else:
            evals = database.get_latest_evals(rid)
        all_metrics_series = database.get_metric_series(rid)
        metric_series = _downsample(all_metrics_series, 500)
        games_by_iter = {row["iteration"]: row["games_total"] for row in all_metrics_series}
        hist_by_opp: dict[str, list] = {}
        for row in database.get_eval_history_slim(rid):
            hist_by_opp.setdefault(row["opponent"], []).append(row)
        eval_history = []
        for opp in anchor_order:
            if opp in hist_by_opp:
                eval_history.extend(_downsample(hist_by_opp[opp], 180))
        eval_history_public = [
            {"iteration": e["iteration"], "opponent": e["opponent"], "score": e["score"], "elo": e["elo"],
             "games": games_by_iter.get(e["iteration"])}
            for e in eval_history
        ]
        metrics_public = [
            {"iteration": m["iteration"], "games_total": m["games_total"], "reward_mean": m["reward_mean"]}
            for m in metric_series
        ]
        progress = database.progress_points(rid)
        if latest_cp is None:
            compare_defaults = {"a": None, "b": None}
        else:
            a_cp = first_eval_cp or latest_cp
            b_cp = None
            for cand in (best_cp, latest_full_cp, latest_cp):
                if cand is not None and cand["id"] != a_cp["id"]:
                    b_cp = cand
                    break
            compare_defaults = {
                "a": _checkpoint_light(a_cp),
                "b": _checkpoint_light(b_cp) if b_cp is not None else None,
            }
        showcase = database.get_showcase_games(rid, limit=8)
        profile = PROFILES.get(run["reward_profile"], get_profile("classic"))
        solver_result = None
        if game_type != "chess":
            solver_result = (database.get_latest_solver_result(rid) or database.get_latest_solver_result() or {}).get("result")
            if solver_result and solver_result.get("model_comparison"):
                mc_cp = str(solver_result["model_comparison"].get("checkpoint", ""))
                if not mc_cp.startswith(rid + "-") and mc_cp != rid:
                    solver_result = dict(solver_result)
                    solver_result.pop("model_comparison", None)
        # Human-vs-model feedback is part of the shared dashboard contract for
        # both modes; 4x4 games are stored even while their trainers are stopped.
        try:
            human_summary = database.human_feedback_summary(rid)
        except Exception:
            human_summary = None
        from ..chess8.reference import stockfish_available
        result.update({
            "run": {
                "id": run["id"], "name": run["name"], "status": run["status"],
                "game_type": game_type,
                "reward_profile": run["reward_profile"], "reward_label": profile.label,
                "created_at": run["created_at"], "notes": run["notes"],
                "config": run.get("config", {}), "is_best_available": best_cp is not None,
            },
            "game_type": game_type,
            "human_feedback": human_summary,
            "stockfish_available": stockfish_available(),
            "stockfish": stockfish_available(),
            "anchors": anchor_defs,
            "live": _live_status(run, live, paused),
            "metrics": metrics_public,
            "latest_metric": _metric_public(latest) if latest else None,
            "evals": [_eval_public(e) for e in evals],
            "eval_history": eval_history_public,
            "best_checkpoint": _checkpoint_light(best_cp) if best_cp else None,
            "latest_checkpoint": _checkpoint_light(latest_cp) if latest_cp else None,
            "compare_defaults": compare_defaults,
            "progress": progress,
            "checkpoints_total": checkpoints_total,
            "showcase": [
                {
                    "id": g["id"], "iteration": g["iteration"], "white_agent": g["white_agent"],
                    "black_agent": g["black_agent"], "white_kind": g["white_kind"],
                    "black_kind": g["black_kind"], "result": g["result"],
                    "termination": g["termination"], "plies": g["plies"],
                    "created_at": g["created_at"],
                }
                for g in showcase
            ],
            "reward_profile": profile.to_dict(),
            "solver": solver_result,
            "profiles": [p.to_dict() for p in PROFILES.values()],
            "runs": [
                {
                    "id": r["id"], "name": r["name"], "status": r["status"],
                    "game_type": _game_type_of(r),
                    "reward_profile": r["reward_profile"],
                    "reward_label": PROFILES[r["reward_profile"]].label if r["reward_profile"] in PROFILES else r["reward_profile"],
                    "created_at": r["created_at"],
                }
                for r in sorted(database.list_runs(), key=lambda x: x["created_at"])
            ],
            "db": database.stats(),
        })
        return result

    def build_tick(run_id: Optional[str] = None) -> dict:
        run = _run_or_default(run_id)
        if run is None:
            return {"server_time": time.time(), "run_id": None, "live": _live_status(None, None, False)}
        rid = run["id"]
        live = database.get_live(rid)
        paused = database.is_paused(rid)
        latest = database.latest_metric(rid)
        from ..chess8.reference import stockfish_available
        return {
            "server_time": time.time(),
            "run_id": rid,
            "run_status": run["status"],
            "live": _live_status(run, live, paused),
            "latest_metric": _metric_public(latest) if latest else None,
            "evals": [_eval_public(e) for e in database.get_latest_evals(rid)],
            "human_feedback": database.human_feedback_summary(rid),
            "stockfish": stockfish_available(),
            "db": database.stats(),
        }

    def _favicon(name: str, media_type: str):
        path = PROJECT_ROOT / name
        if not path.is_file():
            raise HTTPException(status_code=404)
        return FileResponse(str(path), media_type=media_type, headers={"Cache-Control": "public, max-age=86400"})

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon_ico():
        return _favicon("favicon.ico", "image/x-icon")

    @app.get("/favicon.svg", include_in_schema=False)
    def favicon_svg():
        return _favicon("favicon.svg", "image/svg+xml")

    @app.get("/favicon.png", include_in_schema=False)
    def favicon_png():
        return _favicon("favicon.png", "image/png")

    @app.get("/")
    def index():
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            return JSONResponse({"error": "frontend not built"}, status_code=503)
        return FileResponse(str(index_file), media_type="text/html; charset=utf-8", headers={"Cache-Control": "no-cache"})

    @app.get("/api/health")
    def health():
        return {"ok": True, "time": time.time(), "db": database.stats()}

    @app.get("/api/live")
    def api_live(run_id: Optional[str] = None):
        return build_live(run_id)

    @app.get("/api/stream")
    async def api_stream(request: Request, run_id: Optional[str] = None):
        async def gen():
            # send an initial event immediately
            try:
                yield "event: tick\ndata: " + json.dumps(await asyncio.to_thread(build_tick, run_id)) + "\n\n"
            except Exception as exc:  # pragma: no cover
                yield "event: error\ndata: " + json.dumps({"error": str(exc)}) + "\n\n"
                return
            while True:
                if await request.is_disconnected():
                    break
                await asyncio.sleep(1.0)
                try:
                    payload = await asyncio.to_thread(build_tick, run_id)
                    yield "event: tick\ndata: " + json.dumps(payload) + "\n\n"
                except Exception as exc:  # pragma: no cover
                    yield "event: error\ndata: " + json.dumps({"error": str(exc)}) + "\n\n"
                    break
        return StreamingResponse(gen(), media_type="text/event-stream", headers={
            "Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive",
        })

    @app.get("/api/runs")
    def api_runs():
        return {"runs": database.list_runs(), "active": database.get_active_run()}

    def _api_game_chess(g: dict, moves: list[str], game_type: str) -> dict:
        import chess as pychess
        from ..chess8.rules import board_to_strings as board8_strings, move_notation as move8_notation
        start_fen = (g.get("reward_breakdown") or {}).get("start_fen")
        board = pychess.Board(start_fen) if start_fen else pychess.Board()
        legal_count = board.legal_moves.count()
        states = [{
            "ply": 0, "board": board8_strings(board),
            "turn": 0 if board.turn == pychess.WHITE else 1,
            "last_move": None, "check": False, "legal_count": legal_count,
        }]
        move_list = []
        for idx, uci in enumerate(moves):
            try:
                move = pychess.Move.from_uci(uci)
            except ValueError as exc:
                raise HTTPException(500, f"stored move is invalid: {exc}")
            if not board.is_legal(move):
                raise HTTPException(500, f"stored game cannot be replayed: illegal move {uci}")
            mover = 0 if board.turn == pychess.WHITE else 1
            info = move8_notation(board, move)
            board.push(move)
            check = board.is_check()
            legal_next = board.legal_moves.count()
            mate = check and legal_next == 0
            lm = {
                "from": move.from_square, "to": move.to_square, "uci": uci,
                "notation": info["notation"], "capture": info["capture"],
                "check": check, "mate": mate,
            }
            states.append({
                "ply": idx + 1, "board": board8_strings(board),
                "turn": 0 if board.turn == pychess.WHITE else 1,
                "last_move": lm, "check": check, "legal_count": legal_next,
            })
            move_list.append({
                "uci": uci, "notation": info["notation"], "ply": idx + 1,
                "color": "white" if mover == 0 else "black",
            })
        return {
            "game": {
                "id": g["id"], "run_id": g["run_id"], "iteration": g["iteration"],
                "checkpoint_id": g["checkpoint_id"], "white_agent": g["white_agent"],
                "black_agent": g["black_agent"], "white_kind": g["white_kind"],
                "black_kind": g["black_kind"], "result": g["result"],
                "termination": g["termination"], "plies": g["plies"], "created_at": g["created_at"],
                "reward_white": g["reward_white"], "reward_black": g["reward_black"],
                "reward_breakdown": g["reward_breakdown"], "game_type": game_type,
                "start_fen": start_fen,
            },
            "moves": move_list,
            "states": states,
            "result": g["result"], "termination": g["termination"],
        }

    @app.get("/api/runs/{run_id}/games")
    def api_games(
        run_id: str, checkpoint_id: Optional[str] = None, result: Optional[str] = None,
        color: Optional[str] = None, kind: Optional[str] = None,
        limit: int = Query(40, ge=1, le=200), offset: int = Query(0, ge=0),
    ):
        if not database.get_run(run_id):
            raise HTTPException(404, "run not found")
        games, total = database.get_games(
            run_id, checkpoint_id=checkpoint_id, result=result, color=color,
            kind=kind, limit=limit, offset=offset,
        )
        out = []
        for g in games:
            out.append({
                "id": g["id"], "iteration": g["iteration"], "checkpoint_id": g["checkpoint_id"],
                "white_agent": g["white_agent"], "black_agent": g["black_agent"],
                "white_kind": g["white_kind"], "black_kind": g["black_kind"],
                "result": g["result"], "termination": g["termination"], "plies": g["plies"],
                "reward_white": g["reward_white"], "reward_black": g["reward_black"],
                "created_at": g["created_at"],
            })
        return {"games": out, "total": total, "limit": limit, "offset": offset}

    @app.get("/api/games/{game_id}")
    def api_game(game_id: int):
        g = database.get_game(game_id)
        if not g:
            raise HTTPException(404, "game not found")
        run = database.get_run(g["run_id"])
        game_type = _game_type_of(run)
        moves = g["moves"].split() if g["moves"] else []
        if game_type == "chess":
            return _api_game_chess(g, moves, game_type)
        try:
            state, terminal = replay(moves)
        except ValueError as exc:
            raise HTTPException(500, f"stored game cannot be replayed: {exc}")
        # reconstruct step by step for boards and notation
        from ..rules import apply_move, legal_moves, move_to_uci, parse_uci
        cur = initial_position()
        states = [{
            "ply": 0, "board": board_to_strings(cur.board), "turn": cur.turn,
            "last_move": None, "check": in_check(cur, cur.turn), "legal_count": len(legal_moves(cur)),
        }]
        move_list = []
        for idx, uci in enumerate(moves):
            mv = parse_uci(uci)
            before = cur
            piece = before.board[mv[0]]
            captured = before.board[mv[1]]
            cur = apply_move(cur, mv)
            legal_next = legal_moves(cur)
            is_check = in_check(cur, cur.turn)
            is_mate = is_check and not legal_next
            notation = _san(mv[0], mv[1], mv[2], piece, captured, is_check, is_mate)
            states.append({
                "ply": idx + 1, "board": board_to_strings(cur.board), "turn": cur.turn,
                "last_move": {"from": mv[0], "to": mv[1], "uci": uci, "notation": notation,
                              "capture": bool(captured), "check": is_check, "mate": is_mate},
                "check": is_check, "legal_count": len(legal_next),
            })
            move_list.append({"uci": uci, "notation": notation, "ply": idx + 1,
                              "color": "white" if before.turn == WHITE else "black"})
        return {
            "game": {
                "id": g["id"], "run_id": g["run_id"], "iteration": g["iteration"],
                "checkpoint_id": g["checkpoint_id"], "white_agent": g["white_agent"],
                "black_agent": g["black_agent"], "white_kind": g["white_kind"],
                "black_kind": g["black_kind"], "result": g["result"],
                "termination": g["termination"], "plies": g["plies"], "created_at": g["created_at"],
                "reward_white": g["reward_white"], "reward_black": g["reward_black"],
                "reward_breakdown": g["reward_breakdown"], "game_type": game_type,
            },
            "moves": move_list,
            "states": states,
            "result": g["result"], "termination": g["termination"],
        }

    @app.get("/api/runs/{run_id}/checkpoints")
    def api_checkpoints(
        run_id: str, scope: str = "important", q: str = "",
        offset: int = Query(0, ge=0), limit: int = Query(20, ge=1, le=200),
    ):
        if not database.get_run(run_id):
            raise HTTPException(404, "run not found")
        if scope not in ("all", "important", "evaluated", "picker", "latest"):
            raise HTTPException(400, "unknown scope")
        items, total, counts = database.checkpoints_page(
            run_id, scope=scope, query=q, offset=offset, limit=limit
        )
        return {
            "checkpoints": [_checkpoint_light(c) for c in items],
            "total": total, "offset": offset, "limit": limit, "scope": scope,
            "counts": counts,
        }

    @app.get("/api/runs/{run_id}/evals")
    def api_evals(run_id: str, checkpoint_id: Optional[str] = None):
        if not database.get_run(run_id):
            raise HTTPException(404, "run not found")
        if checkpoint_id:
            return {"evals": [_eval_public(e) for e in database.get_evals_for_checkpoint(checkpoint_id)]}
        return {"evals": [_eval_public(e) for e in database.get_eval_history(run_id)]}

    @app.get("/api/compare")
    def api_compare(run_id: str, a: str, b: str):
        if not database.get_run(run_id):
            raise HTTPException(404, "run not found")
        cp_a = database.get_checkpoint(a)
        cp_b = database.get_checkpoint(b)
        if not cp_a or not cp_b:
            raise HTTPException(404, "checkpoint not found")
        if cp_a["run_id"] != run_id or cp_b["run_id"] != run_id:
            raise HTTPException(400, "checkpoints belong to another run")

        def pack(cp):
            game_rows, total = database.get_games(run_id, checkpoint_id=cp["id"], limit=6)
            return {
                "checkpoint": _checkpoint_light(cp),
                "evals": [_eval_public(e) for e in database.get_evals_for_checkpoint(cp["id"])],
                "game_count": total,
                "games": [
                    {"id": g["id"], "iteration": g["iteration"], "result": g["result"],
                     "termination": g["termination"], "plies": g["plies"],
                     "white_agent": g["white_agent"], "black_agent": g["black_agent"],
                     "white_kind": g["white_kind"], "black_kind": g["black_kind"]}
                    for g in game_rows
                ],
                "config_games": cp.get("metrics", {}).get("games_total"),
            }

        # latest duel between a and b in either order
        with database.connect() as conn:
            row = conn.execute(
                "SELECT * FROM duel_requests WHERE run_id=? AND "
                "((checkpoint_a=? AND checkpoint_b=?) OR (checkpoint_a=? AND checkpoint_b=?)) "
                "ORDER BY id DESC LIMIT 1",
                (run_id, a, b, b, a),
            ).fetchone()
        duel = None
        if row:
            d = dict(row)
            res = json.loads(d.get("result_json") or "null")
            if res and d["status"] == "done":
                # normalize perspective to a
                if d["checkpoint_a"] != a and res.get("label_a") != a:
                    res = {
                        "games": res["games"], "wins": res["losses"], "draws": res["draws"],
                        "losses": res["wins"], "score": 1.0 - res["score"],
                        "elo": -res["elo"], "avg_plies": res["avg_plies"],
                        "by_color": {
                            "white": res["by_color"]["black"], "black": res["by_color"]["white"],
                        },
                    }
            duel = {"id": d["id"], "status": d["status"], "result": res,
                    "games_requested": d["games"], "checkpoint_a": d["checkpoint_a"],
                    "checkpoint_b": d["checkpoint_b"]}
        return {"a": pack(cp_a), "b": pack(cp_b), "duel": duel,
                "anchors": [{"id": x, "label": ANCHOR_LABELS[x]} for x in ANCHOR_ORDER]}

    @app.post("/api/compare/duel")
    def api_duel_create(req: DuelRequest):
        if not database.get_run(req.run_id):
            raise HTTPException(404, "run not found")
        for cp_id in (req.checkpoint_a, req.checkpoint_b):
            cp = database.get_checkpoint(cp_id)
            if not cp:
                raise HTTPException(404, f"checkpoint not found: {cp_id}")
            if cp["run_id"] != req.run_id:
                raise HTTPException(400, "checkpoint belongs to another run")
        if req.checkpoint_a == req.checkpoint_b:
            raise HTTPException(400, "choose two different checkpoints")
        games = max(10, min(int(req.games), 400))
        duel_id = database.create_duel(req.run_id, req.checkpoint_a, req.checkpoint_b, games)
        return {"duel_id": duel_id, "status": "pending", "games": games}

    @app.get("/api/compare/duel/{duel_id}")
    def api_duel_get(duel_id: int):
        d = database.get_duel(duel_id)
        if not d:
            raise HTTPException(404, "duel not found")
        return d

    @app.post("/api/runs/{run_id}/pause")
    def api_pause(run_id: str):
        if not database.get_run(run_id):
            raise HTTPException(404, "run not found")
        database.set_paused(run_id, True)
        return {"ok": True, "paused": True}

    @app.post("/api/runs/{run_id}/resume")
    def api_resume(run_id: str):
        if not database.get_run(run_id):
            raise HTTPException(404, "run not found")
        database.set_paused(run_id, False)
        return {"ok": True, "paused": False}

    def _model_summary(run: dict) -> dict:
        rid = run["id"]
        live = database.get_live(rid)
        paused = database.is_paused(rid)
        lv = _live_status(run, live, paused)
        service = services.service_status(rid)
        latest_cp = database.latest_checkpoint(rid)
        status = lv["status"]
        if run["status"] == "stopped":
            status = "stopped"
        elif service.get("active") and status in ("stopped", "offline"):
            status = "starting"
        profit = PROFILES.get(run["reward_profile"])
        return {
            "id": rid,
            "name": run["name"],
            "game_type": _game_type_of(run),
            "reward_profile": run["reward_profile"],
            "reward_label": profit.label if profit else run["reward_profile"],
            "status": status,
            "paused": paused,
            "iteration": lv.get("iteration") or (latest_cp["iteration"] if latest_cp else 0),
            "games_played": latest_cp["games_played"] if latest_cp else 0,
            "latest_checkpoint": _checkpoint_light(latest_cp) if latest_cp else None,
            "service_unit": service.get("unit"),
            "service_available": bool(service.get("available")),
            "service_active": bool(service.get("active")),
            "service_active_state": service.get("active_state"),
            "created_at": run["created_at"],
        }

    @app.get("/api/models")
    def api_models():
        runs = sorted(database.list_runs(), key=lambda r: (0 if _game_type_of(r) == "chess" else 1, r["created_at"]))
        return {
            "models": [_model_summary(r) for r in runs],
            "active_run_id": database.get_active_run(),
        }

    @app.post("/api/runs/{run_id}/start")
    def api_start(run_id: str):
        run = database.get_run(run_id)
        if not run:
            raise HTTPException(404, "run not found")
        if _game_type_of(run) == "chess":
            for other in database.list_runs():
                if other["id"] == run_id or _game_type_of(other) != "chess":
                    continue
                if not services.service_status(other["id"]).get("active"):
                    continue
                raise HTTPException(
                    409,
                    f"Es läuft bereits ein 8x8-Lauf ({other['name']}). Stoppe ihn zuerst, damit nicht zwei Modelle gleichzeitig trainieren.",
                )
        database.set_paused(run_id, False)
        try:
            service = services.start_service(run_id)
        except RuntimeError as exc:
            raise HTTPException(503, str(exc))
        database.update_run(run_id, status="running")
        refreshed = database.get_run(run_id)
        return {"ok": True, "service": service, "model": _model_summary(refreshed)}

    @app.post("/api/runs/{run_id}/stop")
    def api_stop(run_id: str):
        run = database.get_run(run_id)
        if not run:
            raise HTTPException(404, "run not found")
        database.set_paused(run_id, False)
        try:
            service = services.stop_service(run_id)
        except RuntimeError as exc:
            raise HTTPException(503, str(exc))
        database.update_run(run_id, status="stopped")
        refreshed = database.get_run(run_id)
        return {"ok": True, "service": service, "model": _model_summary(refreshed)}

    @app.get("/api/solver")
    def api_solver(run_id: Optional[str] = None):
        res = database.get_latest_solver_result(run_id) or database.get_latest_solver_result()
        return {"solver": res["result"] if res else None, "created_at": res["created_at"] if res else None}

    # ---------------- human vs checkpoint game mode ----------------
    play_model_cache: dict[str, object] = {}

    def _get_play_model(cp: dict):
        model = play_model_cache.get(cp["id"])
        if model is not None:
            return model
        import torch
        from ..network import load_checkpoint
        torch.set_num_threads(2)
        model, _ = load_checkpoint(cp["path"], "cpu")
        model.eval()
        play_model_cache[cp["id"]] = model
        if len(play_model_cache) > 8:
            play_model_cache.pop(next(iter(play_model_cache)))
        return model

    def _ai_choose_move(cp: dict, game, style: str):
        import torch
        from ..encoding import encode_position, index_to_action, legal_mask
        moves = game.legal_moves()
        if not moves:
            raise ValueError("no legal moves for AI")
        if style == "varied":
            # Varied: mostly sampled from the policy, with a small chance of a random legal move.
            if torch.rand(1).item() < 0.06:
                import random
                return random.choice(moves)
        model = _get_play_model(cp)
        x = torch.from_numpy(encode_position(game.pos, game.repetition_count())).unsqueeze(0)
        mask = torch.from_numpy(legal_mask(moves)).unsqueeze(0)
        with torch.inference_mode():
            logits, _ = model(x)
        logits = logits.masked_fill(~mask, -1e9)
        if style == "varied":
            probs = torch.softmax(logits, dim=-1)
            idx = int(torch.multinomial(probs, 1).item())
        else:
            idx = int(logits.argmax(dim=-1).item())
        move = index_to_action(idx)
        if move not in moves:
            move = moves[0]
        return move

    def _play_replay(moves_u: list[str], human_color: int) -> tuple:
        """Replay stored human/AI moves; returns (game, move_list, last_move, terminal)."""
        game = new_game()
        move_list = []
        last = None
        for i, uci in enumerate(moves_u):
            try:
                mv = parse_uci(uci)
            except ValueError as exc:
                raise HTTPException(500, f"stored move is invalid: {exc}")
            legal = game.legal_moves()
            if mv not in legal:
                raise HTTPException(500, f"stored move is illegal: {uci}")
            mover = game.pos.turn
            piece = game.pos.board[mv[0]]
            captured = game.pos.board[mv[1]]
            game.push(mv)
            legal_next = game.legal_moves()
            check = in_check(game.pos, game.pos.turn)
            mate = check and not legal_next
            notation = _san(mv[0], mv[1], mv[2], piece, captured, check, mate)
            last = {
                "from": mv[0], "to": mv[1], "uci": uci, "notation": notation,
                "capture": bool(captured), "check": check, "mate": mate,
            }
            move_list.append({
                "uci": uci, "notation": notation, "ply": i + 1, "side": mover,
                "by": "human" if mover == human_color else "ai",
                "capture": bool(captured), "check": check, "mate": mate,
            })
        legal_now = game.legal_moves()
        terminal = game.terminal(legal_now)
        return game, move_list, last, terminal

    chess_play_model_cache: dict[str, object] = {}

    def _get_chess_play_model(cp: dict):
        key = "chess:" + cp["id"]
        model = chess_play_model_cache.get(key)
        if model is not None:
            return model
        import torch
        from ..chess8.network import load_checkpoint as load_chess_checkpoint
        torch.set_num_threads(2)
        model, _ = load_chess_checkpoint(cp["path"], "cpu")
        model.eval()
        chess_play_model_cache[key] = model
        if len(chess_play_model_cache) > 4:
            chess_play_model_cache.pop(next(iter(chess_play_model_cache)))
        return model

    def _chess_ai_choose_move(cp: dict, board: pychess.Board, style: str):
        import random
        import torch
        from ..chess8.encoding import encode_board, index_to_action, legal_mask
        moves = list(board.legal_moves)
        if not moves:
            raise ValueError("no legal moves for AI")
        if style == "varied" and torch.rand(1).item() < 0.06:
            return random.choice(moves)
        model = _get_chess_play_model(cp)
        x = torch.from_numpy(encode_board(board)).unsqueeze(0)
        mask = torch.from_numpy(legal_mask(moves)).unsqueeze(0)
        with torch.inference_mode():
            logits, _ = model(x)
        logits = logits.masked_fill(~mask, -1e9)
        if style == "varied":
            probs = torch.softmax(logits, dim=-1)
            idx = int(torch.multinomial(probs, 1).item())
        else:
            idx = int(logits.argmax(dim=-1).item())
        move = index_to_action(idx)
        if move not in moves:
            move = moves[0]
        return move

    def _play_replay_chess(moves_u: list[str], human_color: int):
        """Replay stored moves on standard chess; returns (board, move_list, last_move, terminal)."""
        from ..chess8.rules import move_notation as chess_notation, terminal_for as chess_terminal_for
        board = pychess.Board()
        move_list = []
        last = None
        for i, uci in enumerate(moves_u):
            try:
                mv = pychess.Move.from_uci(uci)
            except ValueError as exc:
                raise HTTPException(500, f"stored move is invalid: {exc}")
            if not board.is_legal(mv):
                raise HTTPException(500, f"stored move is illegal: {uci}")
            mover = 0 if board.turn == pychess.WHITE else 1
            info = chess_notation(board, mv)
            board.push(mv)
            check = board.is_check()
            mate = board.is_checkmate()
            last = {
                "from": mv.from_square, "to": mv.to_square, "uci": uci,
                "notation": info["notation"], "capture": info["capture"],
                "check": check, "mate": mate,
            }
            move_list.append({
                "uci": uci, "notation": info["notation"], "ply": i + 1, "side": mover,
                "by": "human" if mover == human_color else "ai",
                "capture": info["capture"], "check": check, "mate": mate,
            })
        terminal = chess_terminal_for(board)
        return board, move_list, last, terminal

    def _ensure_human_game_saved(session: dict) -> Optional[dict]:
        run = database.get_run(session["run_id"])
        if not run:
            return None
        moves_u = session["moves"].split() if session.get("moves") else []
        if not moves_u:
            return None
        return _ensure_finished_human_game(run, session, moves_u, _game_type_of(run))

    def _human_game_brief(session_id: str) -> Optional[dict]:
        game = database.get_human_game_by_session(session_id)
        if not game:
            return None
        return {
            "id": game["id"], "status": game["status"], "result": game["result"],
            "termination": game["termination"], "plies": game["plies"],
            "human_won": game["human_won"], "analysis": game["analysis"], "training": game["training"],
            "updated_at": game["updated_at"],
        }

    @app.get("/api/human-games")
    def api_human_games(run_id: Optional[str] = None, limit: int = 20, offset: int = 0):
        run = _run_or_default(run_id)
        if not run:
            return {"games": [], "total": 0, "summary": None, "stockfish": False}
        rid = run["id"]
        games, total = database.list_human_games(rid, limit=limit, offset=offset)
        for g in games:
            g.pop("fens", None)
            g.pop("moves", None)
            g["move_count"] = int(g.get("plies", 0))
        from ..chess8.reference import stockfish_available
        return {
            "run_id": rid,
            "games": games,
            "total": total,
            "summary": database.human_feedback_summary(rid),
            "stockfish": stockfish_available(),
        }

    @app.get("/api/human-games/{game_id}")
    def api_human_game_detail(game_id: int):
        game = database.get_human_game(game_id)
        if not game:
            raise HTTPException(404, "Menschliche Partie nicht gefunden.")
        positions = database.get_human_positions(game["run_id"], game_id=game["id"])
        updates = database.get_human_feedback_updates(game["run_id"], limit=50)
        training_update = None
        upd_id = (game.get("training") or {}).get("update_id")
        if upd_id is None:
            upd_id = (game.get("training") or {}).get("update", {}).get("update_id")
        if upd_id is not None:
            training_update = next((u for u in updates if int(u["id"]) == int(upd_id)), None)
        return {
            "game": game,
            "positions": positions,
            "training_update": training_update,
            "summary": database.human_feedback_summary(game["run_id"]),
        }

    @app.post("/api/human-games/{game_id}/requeue")
    def api_human_game_requeue(game_id: int):
        game = database.get_human_game(game_id)
        if not game:
            raise HTTPException(404, "Menschliche Partie nicht gefunden.")
        if game["status"] not in ("error", "stored", "analyzed", "done"):
            raise HTTPException(409, "Partie wird bereits verarbeitet.")
        database.update_human_game(int(game_id), status="pending", analysis={}, training={})
        return {"ok": True, "game": database.get_human_game(game_id)}

    def _play_public_chess(session: dict) -> dict:
        from ..chess8.rules import board_to_strings as board8_strings
        run_id = session["run_id"]
        cp = database.get_checkpoint(session["checkpoint_id"])
        if not cp or cp["run_id"] != run_id:
            raise HTTPException(410, "Die gewählte Version ist nicht mehr vorhanden.")
        human_color = int(session["human_color"])
        moves_u = session["moves"].split() if session["moves"] else []
        board, move_list, last, terminal = _play_replay_chess(moves_u, human_color)
        turn_idx = 0 if board.turn == pychess.WHITE else 1
        your_turn = terminal is None and turn_idx == human_color
        your_legal = []
        if your_turn:
            promo_chars = {pychess.QUEEN: "q", pychess.ROOK: "r", pychess.BISHOP: "b", pychess.KNIGHT: "n"}
            for mv in board.legal_moves:
                your_legal.append({
                    "uci": mv.uci(), "from": mv.from_square, "to": mv.to_square,
                    "promo": promo_chars.get(mv.promotion) if mv.promotion else None,
                    "capture": board.is_capture(mv),
                })
        if terminal is None:
            status = "your_turn" if your_turn else "ai_turn"
            result = None
            termination = None
        elif terminal.result == "1/2-1/2":
            status = "draw"
            result = terminal.result
            termination = terminal.reason
        elif terminal.winner == human_color:
            status = "win"
            result = terminal.result
            termination = terminal.reason
        else:
            status = "loss"
            result = terminal.result
            termination = terminal.reason
        human_game = None
        if terminal is not None:
            saved = _ensure_human_game_saved(session)
            human_game = _human_game_brief(session["id"]) if saved else None
        human_game = None
        if terminal is not None:
            try:
                _ensure_human_game_saved(session)
            except Exception:
                pass
            human_game = _human_game_brief(session["id"])
        return {
            "session_id": session["id"],
            "run_id": run_id,
            "game_type": "chess",
            "human_game": human_game,
            "checkpoint_id": cp["id"],
            "checkpoint": _checkpoint_light(cp),
            "human_color": human_color,
            "style": session["style"],
            "moves": move_list,
            "board": board8_strings(board),
            "turn": turn_idx,
            "check": board.is_check(),
            "legal_moves": your_legal,
            "last_move": last,
            "status": status,
            "result": result,
            "termination": termination,
            "your_turn": your_turn,
            "can_undo": any(m["by"] == "human" for m in move_list),
            "ply_count": len(move_list),
            "human_game": human_game,
            "human_game_id": human_game["id"] if human_game else None,
        }

    def _play_advance_ai_chess(cp: dict, moves_u: list[str], human_color: int, style: str, max_moves: int = 1) -> tuple[list[str], Optional[str]]:
        count = 0
        while count < max_moves:
            board, _, _, terminal = _play_replay_chess(moves_u, human_color)
            if terminal is not None:
                return moves_u, terminal.reason
            if (0 if board.turn == pychess.WHITE else 1) == human_color:
                return moves_u, None
            mv = _chess_ai_choose_move(cp, board, style)
            moves_u.append(mv.uci())
            count += 1
        board, _, _, terminal = _play_replay_chess(moves_u, human_color)
        return moves_u, (terminal.reason if terminal is not None else None)

    def _play_public(session: dict) -> dict:
        run = database.get_run(session["run_id"])
        if _game_type_of(run) == "chess":
            return _play_public_chess(session)
        run_id = session["run_id"]
        cp = database.get_checkpoint(session["checkpoint_id"])
        if not cp or cp["run_id"] != run_id:
            raise HTTPException(410, "Die gewählte Version ist nicht mehr vorhanden.")
        human_color = int(session["human_color"])
        moves_u = session["moves"].split() if session["moves"] else []
        game, move_list, last, terminal = _play_replay(moves_u, human_color)
        legal_now = game.legal_moves()
        check = in_check(game.pos, game.pos.turn)
        your_turn = terminal is None and game.pos.turn == human_color
        your_legal = []
        if your_turn:
            for m in legal_now:
                your_legal.append({
                    "uci": move_to_uci(m), "from": m[0], "to": m[1], "promo": m[2],
                    "capture": bool(game.pos.board[m[1]] != 0),
                })
        if terminal is None:
            status = "your_turn" if your_turn else "ai_turn"
            result = None
            termination = None
        elif terminal.result == "1/2-1/2":
            status = "draw"
            result = terminal.result
            termination = terminal.reason
        elif terminal.winner == human_color:
            status = "win"
            result = terminal.result
            termination = terminal.reason
        else:
            status = "loss"
            result = terminal.result
            termination = terminal.reason
        human_game = None
        if terminal is not None:
            saved = _ensure_human_game_saved(session)
            human_game = _human_game_brief(session["id"]) if saved else None
        database.update_human_game
        human_game = None
        if terminal is not None:
            try:
                _ensure_human_game_saved(session)
            except Exception:
                pass
            human_game = _human_game_brief(session["id"])
        return {
            "session_id": session["id"],
            "run_id": run_id,
            "game_type": "tiny",
            "human_game": human_game,
            "checkpoint_id": cp["id"],
            "checkpoint": _checkpoint_light(cp),
            "human_color": human_color,
            "style": session["style"],
            "moves": move_list,
            "board": board_to_strings(game.pos.board),
            "turn": game.pos.turn,
            "check": check,
            "legal_moves": your_legal,
            "last_move": last,
            "status": status,
            "result": result,
            "termination": termination,
            "your_turn": your_turn,
            "can_undo": any(m["by"] == "human" for m in move_list),
            "ply_count": len(move_list),
            "human_game": human_game,
            "human_game_id": human_game["id"] if human_game else None,
        }

    def _play_advance_ai(cp: dict, moves_u: list[str], human_color: int, style: str, max_moves: int = 1) -> tuple[list[str], Optional[str]]:
        """Append AI turns until it is the human's turn or the game ends. Returns (moves, terminal_reason)."""
        count = 0
        while count < max_moves:
            game, _, _, terminal = _play_replay(moves_u, human_color)
            if terminal is not None:
                return moves_u, terminal.reason
            if game.pos.turn == human_color:
                return moves_u, None
            mv = _ai_choose_move(cp, game, style)
            moves_u.append(move_to_uci(mv))
            count += 1
        game, _, _, terminal = _play_replay(moves_u, human_color)
        return moves_u, (terminal.reason if terminal is not None else None)

    @app.post("/api/play/new")
    def api_play_new(req: PlayNewRequest):
        run = database.get_run(req.run_id)
        if not run:
            raise HTTPException(404, "run not found")
        if req.human_color not in (0, 1):
            raise HTTPException(400, "human_color must be 0 (white) or 1 (black)")
        if req.style not in ("best", "varied"):
            raise HTTPException(400, "unknown style")
        cp = database.get_checkpoint(req.checkpoint_id)
        if not cp or cp["run_id"] != req.run_id:
            raise HTTPException(404, "checkpoint not found for this run")
        moves_u: list[str] = []
        if req.human_color == 1:
            if _game_type_of(run) == "chess":
                moves_u, _ = _play_advance_ai_chess(cp, moves_u, req.human_color, req.style, max_moves=1)
            else:
                moves_u, _ = _play_advance_ai(cp, moves_u, req.human_color, req.style, max_moves=1)
        session_id = secrets.token_hex(8)
        database.create_play_session(session_id, req.run_id, cp["id"], req.human_color, req.style, moves_u)
        session = database.get_play_session(session_id)
        return _play_public(session)

    @app.get("/api/play/{session_id}")
    def api_play_get(session_id: str):
        session = database.get_play_session(session_id)
        if not session:
            raise HTTPException(404, "Spiel nicht gefunden.")
        return _play_public(session)

    @app.post("/api/play/move")
    def api_play_move(req: PlayMoveRequest):
        session = database.get_play_session(req.session_id)
        if not session:
            raise HTTPException(404, "Spiel nicht gefunden.")
        cp = database.get_checkpoint(session["checkpoint_id"])
        if not cp:
            raise HTTPException(410, "Die gewählte Version ist nicht mehr vorhanden.")
        human_color = int(session["human_color"])
        moves_u = session["moves"].split() if session["moves"] else []
        run = database.get_run(session["run_id"])
        if _game_type_of(run) == "chess":
            board, _, _, terminal = _play_replay_chess(moves_u, human_color)
            if terminal is not None:
                raise HTTPException(409, "Die Partie ist schon beendet.")
            if (0 if board.turn == pychess.WHITE else 1) != human_color:
                raise HTTPException(409, "Die KI ist am Zug.")
            try:
                mv = pychess.Move.from_uci((req.uci or "").strip().lower())
            except ValueError:
                raise HTTPException(400, "Ungültiger Zug.")
            if not board.is_legal(mv):
                raise HTTPException(400, "Dieser Zug ist nicht erlaubt.")
            moves_u.append(mv.uci())
            _, _, _, terminal_after = _play_replay_chess(moves_u, human_color)
            if terminal_after is None:
                moves_u, _ = _play_advance_ai_chess(cp, moves_u, human_color, session["style"], max_moves=1)
            database.update_play_session(session["id"], moves_u)
            session = database.get_play_session(session["id"])
            return _play_public(session)
        game, _, _, terminal = _play_replay(moves_u, human_color)
        if terminal is not None:
            raise HTTPException(409, "Die Partie ist schon beendet.")
        if game.pos.turn != human_color:
            raise HTTPException(409, "Die KI ist am Zug.")
        try:
            mv = parse_uci(req.uci)
        except ValueError:
            raise HTTPException(400, "Ungültiger Zug.")
        if mv not in game.legal_moves():
            raise HTTPException(400, "Dieser Zug ist nicht erlaubt.")
        moves_u.append(move_to_uci(mv))
        # Let the AI answer (unless the human just ended the game).
        game_after, _, _, terminal_after = _play_replay(moves_u, human_color)
        if terminal_after is None:
            moves_u, _ = _play_advance_ai(cp, moves_u, human_color, session["style"], max_moves=1)
        database.update_play_session(session["id"], moves_u)
        session = database.get_play_session(session["id"])
        return _play_public(session)

    @app.post("/api/play/undo")
    def api_play_undo(req: PlaySessionRequest):
        session = database.get_play_session(req.session_id)
        if not session:
            raise HTTPException(404, "Spiel nicht gefunden.")
        human_color = int(session["human_color"])
        moves_u = session["moves"].split() if session["moves"] else []
        run = database.get_run(session["run_id"])
        if _game_type_of(run) == "chess":
            _, move_list, _, _ = _play_replay_chess(moves_u, human_color)
        else:
            game, move_list, _, _ = _play_replay(moves_u, human_color)
        last_human = -1
        for i, m in enumerate(move_list):
            if m["by"] == "human":
                last_human = i
        if last_human < 0:
            raise HTTPException(409, "Es gibt noch keinen eigenen Zug zum Zurücknehmen.")
        moves_u = moves_u[:last_human]
        database.update_play_session(session["id"], moves_u)
        session = database.get_play_session(session["id"])
        return _play_public(session)

    _backfill_finished_play_sessions()
    return app


__all__ = ["create_app"]
