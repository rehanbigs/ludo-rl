"""Resume interrupted training runs (WSL can be shut down under a running job).

``resume.pt`` holds everything needed to continue (weights, optimizer, update
counter, best score, elapsed time, and any extra state such as the opponent
pool). It is written atomically every few updates. A run that has only
``latest.pt`` + ``metrics.jsonl`` (e.g. started before resume support existed)
is continued from those weights with a fresh optimizer.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch


def save_resume(run: Path, model, opt, state: dict) -> None:
    tmp = run / "resume.pt.tmp"
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "state": state}, tmp)
    os.replace(tmp, run / "resume.pt")


def _metrics(run: Path) -> list[dict]:
    path = run / "metrics.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_resume(run: Path, model, opt, device) -> dict | None:
    """Restore model/optimizer in place; return the saved state dict, or None for a fresh run.

    Also trims metrics.jsonl to the resumed update so the log has no duplicates.
    """
    rows = _metrics(run)
    state = None
    if (run / "resume.pt").exists():
        ck = torch.load(run / "resume.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        state = ck["state"]
    elif (run / "latest.pt").exists() and rows:
        model.load_state_dict(torch.load(run / "latest.pt", map_location=device, weights_only=False)["state_dict"])
        last = rows[-1]
        evals = [r["eval/heuristic"] for r in rows if "eval/heuristic" in r]
        state = {"update": last["update"], "learner_steps": last["learner_steps"], "time": last["time"],
                 "best": max(evals) if evals else -1.0, "bootstrapped_from_latest": True}
    if state is not None:
        kept = [r for r in rows if r["update"] <= state["update"]]
        (run / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kept))
    return state
