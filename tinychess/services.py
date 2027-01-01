"""Start/stop/status helpers for the systemd user training services."""

from __future__ import annotations

import os
import subprocess
from typing import Optional

RUN_SERVICES: dict[str, str] = {
    "tinychess-classic": "tinychess-trainer-classic.service",
    "tinychess-aggressive": "tinychess-trainer-aggressive.service",
    "tinychess-positional": "tinychess-trainer-positional.service",
    "tinychess-winonly": "tinychess-trainer-winonly.service",
    "chess-aggressive": "tinychess-trainer-chess.service",
    "chess-strategic": "tinychess-trainer-chess-strategic.service",
    "chess-potential-s101": "tinychess-trainer-chess-potential.service",
}


def _env() -> dict:
    env = os.environ.copy()
    uid = os.getuid()
    if "XDG_RUNTIME_DIR" not in env:
        env["XDG_RUNTIME_DIR"] = f"/run/user/{uid}"
    if "DBUS_SESSION_BUS_ADDRESS" not in env:
        bus = f"/run/user/{uid}/bus"
        if os.path.exists(bus):
            env["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={bus}"
    return env


def _systemctl(*args: str, timeout: float = 10.0) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            ["systemctl", "--user", *args],
            capture_output=True, text=True, timeout=timeout, env=_env(),
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except FileNotFoundError:
        return 127, "", "systemctl not found"
    except subprocess.TimeoutExpired:
        return 124, "", "systemctl timeout"


def unit_for_run(run_id: str) -> Optional[str]:
    return RUN_SERVICES.get(run_id)


def service_status(run_id: str) -> dict:
    unit = unit_for_run(run_id)
    if not unit:
        return {"available": False, "unit": None, "active": False, "active_state": "unknown",
                "sub_state": "unknown", "load_state": "not-found", "main_pid": 0}
    code, out, err = _systemctl(
        "show", unit, "--property=LoadState,ActiveState,SubState,MainPID", "--no-pager", timeout=4.0,
    )
    if code != 0:
        return {"available": False, "unit": unit, "active": False, "active_state": "unknown",
                "sub_state": "unknown", "load_state": "error", "main_pid": 0, "error": err or out}
    props: dict[str, str] = {}
    for line in out.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            props[k.strip()] = v.strip()
    load_state = props.get("LoadState", "unknown")
    active_state = props.get("ActiveState", "unknown")
    try:
        main_pid = int(props.get("MainPID", "0") or 0)
    except ValueError:
        main_pid = 0
    return {
        "available": load_state == "loaded",
        "unit": unit,
        "active": active_state in ("active", "activating", "reloading"),
        "active_state": active_state,
        "sub_state": props.get("SubState", "unknown"),
        "load_state": load_state,
        "main_pid": main_pid,
    }


def start_service(run_id: str) -> dict:
    unit = unit_for_run(run_id)
    if not unit:
        raise RuntimeError("Für dieses Modell ist kein Trainerdienst hinterlegt.")
    status = service_status(run_id)
    if not status.get("available"):
        raise RuntimeError("Der Trainerdienst ist nicht installiert.")
    if status.get("active_state") == "failed":
        _systemctl("reset-failed", unit, timeout=5.0)
    code, out, err = _systemctl("start", unit, timeout=15.0)
    if code != 0:
        raise RuntimeError(err or out or "Training konnte nicht gestartet werden.")
    return service_status(run_id)


def stop_service(run_id: str) -> dict:
    unit = unit_for_run(run_id)
    if not unit:
        raise RuntimeError("Für dieses Modell ist kein Trainerdienst hinterlegt.")
    status = service_status(run_id)
    if not status.get("available"):
        raise RuntimeError("Der Trainerdienst ist nicht installiert.")
    code, out, err = _systemctl("stop", unit, timeout=20.0)
    if code != 0:
        raise RuntimeError(err or out or "Training konnte nicht gestoppt werden.")
    return service_status(run_id)


__all__ = ["RUN_SERVICES", "unit_for_run", "service_status", "start_service", "stop_service"]
