"""Environment manifest: what a result was measured on, saved inside the result itself.

A latency number means little without the software and hardware state behind it (the OVMS image, the model, the cache
size, the GPU clock, the git commit of the code). `collect()` gathers that; `attach(data)` returns a result dict with it
under "manifest". Every probe is best-effort: a missing tool or file becomes null, never an error, so a measurement is
not lost because `docker` was unavailable. Contains no prompt text and no secrets: the gateway config is only hashed.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

GATEWAY_REPO = Path(__file__).resolve().parent.parent
SERVER_REPO = Path(os.environ.get("NUC_REPO", "~/Desktop/AI_inference")).expanduser()   # nuc-llm-server checkout
MODELS_DIR = Path(os.environ.get("MODELS_DIR", "~/models/ov")).expanduser()
MODEL_DIR = os.environ.get("MODEL_DIR", "gemma-4-26b-a4b-it-int4-ov")
GPU = Path("/sys/class/drm/card0/device/tile0/gt0/freq0")
PACKAGES = ("intel-opencl-icd", "libze-intel-gpu1", "intel-level-zero-npu", "level-zero-npu", "libze1")


def _run(cmd: list[str], cwd: Path | None = None) -> str | None:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=10, cwd=cwd, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def _sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def git_state(repo: Path) -> dict:
    """Commit and whether the working tree differs from it (a dirty tree means the commit alone doesn't reproduce)."""
    sha = _run(["git", "rev-parse", "HEAD"], repo)
    status = _run(["git", "status", "--porcelain", "--untracked-files=no"], repo)
    return {"sha": sha, "dirty": None if status is None else bool(status)}


def model_state(model_dir: Path) -> dict:
    """The model by revision (from the Hugging Face download metadata) and by the hash of what shapes the prompt."""
    meta = _read(model_dir / ".cache/huggingface/download/config.json.metadata")
    return {
        "dir": model_dir.name,
        "hf_revision": meta.splitlines()[0] if meta else None,
        "chat_template_sha256": _sha256(model_dir / "chat_template.jinja"),
        "tokenizer_sha256": _sha256(model_dir / "tokenizer.json"),
        "language_model_bytes": (model_dir / "openvino_language_model.bin").stat().st_size
        if (model_dir / "openvino_language_model.bin").exists() else None,
    }


def ovms_state(container: str = "ovms-llm") -> dict:
    """What the model server is actually running: image, and the flags it was started with (cache size, parsers...)."""
    raw = _run(["docker", "inspect", container, "--format", "{{json .}}"])
    if not raw:
        return {"running": False}
    try:
        info = json.loads(raw)
    except json.JSONDecodeError:
        return {"running": None}
    return {"running": info.get("State", {}).get("Running"), "image_id": info.get("Image"),
            "image": info.get("Config", {}).get("Image"), "args": info.get("Args"),
            "started_at": info.get("State", {}).get("StartedAt")}


def pinned_image(script: Path) -> str | None:
    """The image digest the repo says to run (scripts/ovms_up.sh), to compare with what is running."""
    text = _read(script) or ""
    m = re.search(r"sha256:[0-9a-f]{64}", text)
    return m.group(0) if m else None


def conditions() -> dict:
    """GPU clock, throttle state and package temperature right now. Call at the start and end of a run."""
    temp = None
    for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
        if _read(zone / "type") == "x86_pkg_temp" and (raw := _read(zone / "temp")):
            temp = int(raw) / 1000
    mhz = {k: _read(GPU / f"{k}_freq") for k in ("act", "cur", "max")}
    return {"gpu_mhz": {k: int(v) if v and v.isdigit() else None for k, v in mhz.items()},
            "gpu_throttled": _read(GPU / "throttle/status"), "package_temp_c": temp}


def power_source() -> str:
    """'ac' when a mains supply is online, 'battery' when only a battery is; mini PCs have neither entry."""
    online = [p for p in Path("/sys/class/power_supply").glob("*/online") if _read(p) == "1"]
    if online:
        return "ac"
    return "battery" if list(Path("/sys/class/power_supply").glob("BAT*")) else "ac (no battery present)"


def packages() -> dict:
    out = {}
    for name in PACKAGES:
        v = _run(["dpkg-query", "-W", "-f=${Version}", name])
        if v:
            out[name] = v
    return out


# Taken when the experiment script starts (importing this module is the first thing a run does), so "start" is honest.
_STARTED = (dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), conditions())


def collect(config_path: str | None = None) -> dict:
    cfg = Path(config_path or GATEWAY_REPO / "config.yaml")
    return {
        "started_utc": _STARTED[0],
        "finished_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "command": [sys.executable, *sys.argv],
        "repos": {"llm-gateway": git_state(GATEWAY_REPO), "nuc-llm-server": git_state(SERVER_REPO)},
        "ovms": {**ovms_state(), "pinned_digest_in_repo": pinned_image(SERVER_REPO / "scripts/ovms_up.sh")},
        "model": model_state(MODELS_DIR / MODEL_DIR),
        "gateway_config_sha256": _sha256(cfg),
        "system": {"kernel": os.uname().release, "gpu_driver": "xe", "packages": packages(),
                   "power": power_source()},
        "conditions_start": _STARTED[1],
        "conditions_end": conditions(),
    }


def results_dir() -> Path:
    """experiments/results/, or a dated subfolder of it when RESULTS_SUBDIR is set (new baselines never overwrite old)."""
    out = Path(__file__).parent / "results" / os.environ.get("RESULTS_SUBDIR", "")
    out.mkdir(parents=True, exist_ok=True)
    return out


def attach(data: dict, **kwargs) -> dict:
    """The result plus its manifest. Call it at the point of saving, so the end-of-run conditions are current."""
    return {**data, "manifest": collect(**kwargs)}
