"""End-to-end trainer and web API smoke tests on a tiny temporary run."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tinychess.config import TrainConfig
from tinychess.trainer import Trainer
from tinychess.web.app import create_app


@pytest.fixture(scope="module")
def smoke_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("tinychess_run")
    cfg = TrainConfig(
        run_name="smoke", reward_profile="classic", seed=7, device="cpu",
        data_dir=str(tmp), parallel_games=8, games_per_iter=16, max_iterations=2,
        ppo_epochs=2, minibatch_size=64, channels=16, blocks=1,
        eval_every_iters=10, eval_games_random=8, eval_games_greedy=8,
        eval_games_minimax2=0, eval_games_minimax4=0, eval_minimax_interval=100,
        checkpoint_every_iters=1, backup_every_hours=24.0,
    )
    trainer = Trainer(cfg, run_id="smoke", fresh=True)
    trainer.run()
    return tmp, cfg


def test_training_smoke_persists_consistent_data(smoke_run):
    tmp, cfg = smoke_run
    from tinychess.storage import Database
    from tinychess.rules import replay
    db = Database(tmp / "tinychess.sqlite3")
    run = db.get_run("smoke")
    assert run is not None and run["status"] == "stopped"
    metrics = db.get_metrics("smoke")
    assert len(metrics) == 2
    assert metrics[-1]["games_total"] == 32
    assert metrics[-1]["shaping_alpha"] < metrics[0]["shaping_alpha"]
    cps = db.get_checkpoints("smoke")
    assert len(cps) >= 3  # initial + iteration 1 + iteration 2
    assert any(c["kind"] == "initial" for c in cps)
    live = db.get_live("smoke")
    assert live["status"] == "stopped"

    games, total = db.get_games("smoke", limit=100)
    assert total == 32
    for g in games:
        assert g["reward_white"] == pytest.approx(-g["reward_black"])
        detail = db.get_game(g["id"])
        final, term = replay(detail["moves"].split())
        assert term is not None
        assert term.result == g["result"] == detail["result"]
        assert len(detail["moves"].split()) == g["plies"]

    # evaluation at iteration 1 ran for random and greedy
    evals = db.get_latest_evals("smoke")
    assert {e["opponent"] for e in evals} == {"random", "greedy"}
    for e in evals:
        assert e["games"] == 8
        assert e["wins"] + e["draws"] + e["losses"] == 8

    # resume: start a new trainer on the same run and make one more iteration
    cfg2 = TrainConfig(**{**cfg.to_dict(), "max_iterations": 3, "eval_every_iters": 1000})
    trainer2 = Trainer(cfg2, run_id="smoke", fresh=False)
    trainer2.run()
    assert len(db.get_metrics("smoke")) == 3
    assert db.get_metrics("smoke")[-1]["games_total"] == 48


def test_web_api_flow(smoke_run):
    tmp, _ = smoke_run
    app = create_app(tmp)
    client = TestClient(app)

    r = client.get("/")
    assert r.status_code == 200 and "Tiny Chess" in r.text
    assert 'rel="icon"' in r.text and "/favicon.svg" in r.text and "data:," not in r.text
    for path, media_type in (
        ("/favicon.svg", "image/svg+xml"),
        ("/favicon.ico", "image/x-icon"),
        ("/favicon.png", "image/png"),
    ):
        icon = client.get(path)
        assert icon.status_code == 200 and icon.headers["content-type"].startswith(media_type)
        assert len(icon.content) > 0
    assert client.get("/api/health").json()["ok"] is True

    live = client.get("/api/live").json()
    assert live["run"]["id"] == "smoke"
    assert len(live["metrics"]) >= 2
    assert live["checkpoints_total"] >= 3
    assert "checkpoints" not in live
    assert live["compare_defaults"]["a"] is not None
    assert live["compare_defaults"]["b"] is not None
    assert live["latest_checkpoint"] is not None
    assert len(live["showcase"]) > 0
    assert live["reward_profile"]["name"] == "classic"
    assert live["anchors"][0]["id"] == "random"

    games = client.get("/api/runs/smoke/games?limit=5").json()
    assert games["total"] == 48 and len(games["games"]) == 5
    gid = games["games"][0]["id"]
    detail = client.get(f"/api/games/{gid}").json()
    assert len(detail["states"]) == detail["game"]["plies"] + 1
    assert len(detail["moves"]) == detail["game"]["plies"]
    assert all("board" in s and len(s["board"]) == 16 for s in detail["states"])
    # result of last state matches stored game
    assert detail["result"] == detail["game"]["result"]

    page_all = client.get("/api/runs/smoke/checkpoints?scope=all&limit=2&offset=0").json()
    assert page_all["total"] >= 3 and len(page_all["checkpoints"]) == 2
    assert page_all["counts"]["all"] >= 3
    page_more = client.get("/api/runs/smoke/checkpoints?scope=all&limit=2&offset=2").json()
    assert len(page_more["checkpoints"]) >= 1
    newest = client.get("/api/runs/smoke/checkpoints?scope=latest&limit=3").json()
    games = [c["games_played"] for c in newest["checkpoints"]]
    assert games == sorted(games, reverse=True)
    assert newest["checkpoints"][0]["games_played"] >= page_all["checkpoints"][0]["games_played"]
    imp = client.get("/api/runs/smoke/checkpoints?scope=important&limit=50").json()
    assert imp["total"] >= 2
    search = client.get("/api/runs/smoke/checkpoints?scope=picker&q=Start").json()
    assert search["total"] >= 1 and search["checkpoints"][0]["kind"] == "initial"
    picker = client.get("/api/runs/smoke/checkpoints?scope=picker&limit=50").json()
    cps = picker["checkpoints"]
    a, b = cps[1]["id"], cps[-1]["id"]
    cmp = client.get(f"/api/compare?run_id=smoke&a={a}&b={b}").json()
    assert cmp["a"]["checkpoint"]["id"] == a
    assert "evals" in cmp["a"] and "games" in cmp["a"]
    assert cmp["duel"] is None

    # pause / resume control
    assert client.post("/api/runs/smoke/pause").json()["paused"] is True
    assert client.post("/api/runs/smoke/resume").json()["paused"] is False

    # duel request can be created; no trainer is running to finish it here
    resp = client.post("/api/compare/duel", json={"run_id": "smoke", "checkpoint_a": a, "checkpoint_b": b, "games": 10})
    assert resp.status_code == 200
    duel_id = resp.json()["duel_id"]
    duel = client.get(f"/api/compare/duel/{duel_id}").json()
    assert duel["status"] == "pending"


def test_human_play_mode(smoke_run):
    tmp, _ = smoke_run
    app = create_app(tmp)
    client = TestClient(app)
    live = client.get("/api/live").json()
    rid = live["run"]["id"]
    cp = client.get(f"/api/runs/{rid}/checkpoints?scope=picker&limit=1").json()["checkpoints"][0]

    r = client.post("/api/play/new", json={
        "run_id": rid, "checkpoint_id": cp["id"], "human_color": 0, "style": "best",
    })
    assert r.status_code == 200
    s = r.json()
    assert s["status"] == "your_turn" and s["your_turn"] is True
    assert s["checkpoint_id"] == cp["id"] and len(s["legal_moves"]) == 7
    assert len(s["board"]) == 16 and s["ply_count"] == 0 and s["can_undo"] is False

    mv = s["legal_moves"][0]
    r = client.post("/api/play/move", json={"session_id": s["session_id"], "uci": mv["uci"]})
    assert r.status_code == 200
    s2 = r.json()
    assert s2["moves"][0]["uci"] == mv["uci"] and s2["moves"][0]["by"] == "human"
    assert s2["ply_count"] >= 1
    if s2["status"] == "your_turn":
        assert s2["moves"][-1]["by"] == "ai" and s2["ply_count"] == 2
    else:
        assert s2["status"] in ("win", "loss", "draw") and s2["termination"]

    bad = client.post("/api/play/move", json={"session_id": s["session_id"], "uci": "a1a4"})
    assert bad.status_code in (400, 409)
    undo = client.post("/api/play/undo", json={"session_id": s["session_id"]})
    assert undo.status_code == 200
    u = undo.json()
    assert u["ply_count"] == 0 and u["status"] == "your_turn" and u["can_undo"] is False

    r = client.post("/api/play/new", json={
        "run_id": rid, "checkpoint_id": cp["id"], "human_color": 1, "style": "varied",
    })
    assert r.status_code == 200
    sb = r.json()
    assert sb["ply_count"] == 1 and sb["moves"][0]["by"] == "ai"
    assert sb["status"] == "your_turn" and sb["can_undo"] is False
    assert len(sb["legal_moves"]) > 0

    r = client.post("/api/play/undo", json={"session_id": sb["session_id"]})
    assert r.status_code == 409
    got = client.get("/api/play/" + sb["session_id"])
    assert got.status_code == 200 and got.json()["ply_count"] == 1

    assert client.get("/api/play/does-not-exist").status_code == 404
    r = client.post("/api/play/new", json={
        "run_id": rid, "checkpoint_id": "does-not-exist", "human_color": 0,
    })
    assert r.status_code == 404
