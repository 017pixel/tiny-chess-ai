from __future__ import annotations

from pathlib import Path

from tinychess.retention import keep_checkpoint_ids
from tinychess.storage import Database


def test_keep_checkpoint_ids_preserves_stages_best_and_pins():
    rows = [
        {"id": "init", "iteration": 0, "kind": "initial", "is_best": 0},
        {"id": "early", "iteration": 1, "kind": "periodic", "is_best": 0},
        {"id": "old-10", "iteration": 10, "kind": "periodic", "is_best": 0},
        {"id": "old-20", "iteration": 20, "kind": "periodic", "is_best": 0},
        {"id": "old-30", "iteration": 30, "kind": "periodic", "is_best": 0},
        {"id": "old-40", "iteration": 40, "kind": "periodic", "is_best": 0},
        {"id": "old-50", "iteration": 50, "kind": "periodic", "is_best": 0},
        {"id": "recent-60", "iteration": 60, "kind": "periodic", "is_best": 0},
        {"id": "stage-100", "iteration": 100, "kind": "periodic", "is_best": 0},
        {"id": "recent-110", "iteration": 110, "kind": "periodic", "is_best": 0},
        {"id": "stage-200", "iteration": 200, "kind": "periodic", "is_best": 0},
        {"id": "recent-210", "iteration": 210, "kind": "periodic", "is_best": 0},
        {"id": "recent-220", "iteration": 220, "kind": "periodic", "is_best": 0},
        {"id": "latest-230", "iteration": 230, "kind": "periodic", "is_best": 0},
        {"id": "pin-37", "iteration": 37, "kind": "periodic", "is_best": 0, "pinned": True},
        {"id": "mile-50", "iteration": 50, "kind": "milestone", "is_best": 0},
        {"id": "best-120", "iteration": 120, "kind": "periodic", "is_best": 1},
        {"id": "fb-140", "iteration": 140, "kind": "feedback", "is_best": 0},
    ]
    keep = keep_checkpoint_ids(rows, extra_keep=set(), stage_iters=100)
    assert {"init", "early", "pin-37", "mile-50", "stage-100", "best-120",
            "fb-140", "stage-200", "recent-210", "recent-220", "latest-230"} <= keep
    assert "old-10" not in keep and "old-50" not in keep


def test_prune_archives_metadata_and_deletes_only_unneeded_weights(tmp_path: Path):
    data_dir = tmp_path / "data"
    cp_dir = data_dir / "runs" / "r1" / "checkpoints"
    cp_dir.mkdir(parents=True)
    db = Database(data_dir / "tinychess.sqlite3")
    db.create_run("r1", "Run 1", {"game_type": "chess"}, "chess_strategic")

    def add(cp_id, iteration, kind="periodic", is_best=False, metrics=None):
        path = cp_dir / f"{cp_id}.pt"
        path.write_bytes(b"weights")
        db.insert_checkpoint(cp_id, "r1", iteration, iteration * 32, kind, str(path), metrics or {}, is_best=is_best)
        return path

    paths = {}
    for it in (0, 1, 2, 10, 20, 30, 40, 50, 60, 100, 200, 300):
        kind = "initial" if it == 0 else "periodic"
        paths[it] = add(f"r1-it{it:04d}", it, kind, metrics={"eval_composite": 0.1} if it == 10 else {})
    add("r1-mile", 3, "milestone")
    add("r1-fb", 4, "feedback")
    add("r1-best", 120, "periodic", is_best=True)
    db.pin_checkpoints(["r1-it0020"])

    dropped = db.prune_checkpoints("r1", stage_iters=100)
    active_ids = {cp["id"] for cp in db.get_checkpoints("r1")}
    assert dropped >= 3
    assert {"r1-it0000", "r1-it0001", "r1-it0020", "r1-it0060", "r1-it0100", "r1-it0200", "r1-it0300", "r1-mile", "r1-fb", "r1-best"} <= active_ids
    assert "r1-it0002" not in active_ids and "r1-it0010" not in active_ids and "r1-it0030" not in active_ids
    assert not paths[2].exists() and not paths[10].exists() and not paths[30].exists()
    assert paths[1].exists() and paths[100].exists() and paths[300].exists()
    assert db.get_checkpoint("r1-it0010") is None
    # Metadata stays available for eval/progress history.
    assert any(p["iteration"] == 10 for p in db.progress_points("r1"))
    assert db.count_checkpoints("r1") == len(active_ids)


def test_prune_backups_keeps_only_newest_auto_and_named_safety(tmp_path: Path):
    db = Database(tmp_path / "db.sqlite3")
    backups = tmp_path / "backups"
    backups.mkdir()
    for stamp in ("20260101-000000", "20260102-000000", "20260103-000000"):
        (backups / f"tinychess-{stamp}.sqlite3").write_bytes(b"x")
    safety = backups / "tinychess-pre-project-20260101.sqlite3"
    safety.write_bytes(b"keep")
    removed = db.prune_backups(backups, keep=2)
    assert removed == 1
    assert not (backups / "tinychess-20260101-000000.sqlite3").exists()
    assert (backups / "tinychess-20260103-000000.sqlite3").exists()
    assert safety.exists()


def test_delete_games_before_keep_last(tmp_path: Path):
    db = Database(tmp_path / "db.sqlite3")
    db.create_run("r1", "Run 1", {"game_type": "tiny"}, "classic")
    games = []
    for i in range(6):
        games.append({
            "run_id": "r1", "iteration": i, "checkpoint_id": None,
            "white_agent": "a", "black_agent": "b", "white_kind": "learner", "black_kind": "random",
            "result": "1-0", "termination": "checkmate", "plies": 10, "moves": "a1a2",
            "reward_white": 1.0, "reward_black": -1.0,
        })
    db.insert_games(games)
    assert db.delete_games_before_keep_last("r1", 2) == 4
    rows, total = db.get_games("r1", limit=20)
    assert total == 2 and len(rows) == 2
