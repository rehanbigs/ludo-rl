"""Self-describing checkpoint format.

A checkpoint is a ``torch.save``'d dict::

    {
      "format": "ludo_rl/1",
      "features": "v2",            # observation encoder (ludo_rl.features)
      "arch": "mlp_ln",            # ludo_rl.models.ActorCritic arch
      "hidden": [512, 256],
      "state_dict": {...},         # ActorCritic weights
      "obs_norm": {mean, var, count} | None,
      "meta": {...}                # free-form: provenance, results, step, config
    }

Old notebook checkpoints were bare state dicts with no record of which encoder
or normaliser they needed; ``scripts/convert_legacy.py`` wraps them in this format.
"""

from __future__ import annotations

from pathlib import Path

import torch

from ludo_rl.features import get_encoder
from ludo_rl.models import ActorCritic
from ludo_rl.normalization import RunningMeanStd

FORMAT = "ludo_rl/1"


def save(path, model: ActorCritic, features: str, obs_norm: RunningMeanStd | None = None,
         meta: dict | None = None, hidden=(512, 256)) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": FORMAT,
            "features": features,
            "arch": model.arch,
            "hidden": list(hidden),
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "obs_norm": obs_norm.state_dict() if obs_norm is not None else None,
            "meta": meta or {},
        },
        path,
    )


def load(path, device="cpu"):
    """Return ``(model, features, obs_norm_or_None, meta)``."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict) or ckpt.get("format") != FORMAT:
        raise ValueError(
            f"{path} is not a {FORMAT} checkpoint (a bare notebook state_dict?). "
            "Convert it with scripts/convert_legacy.py first."
        )
    _, dim = get_encoder(ckpt["features"])
    model = ActorCritic(dim, arch=ckpt["arch"], hidden=tuple(ckpt["hidden"])).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    norm = None
    if ckpt.get("obs_norm") is not None:
        norm = RunningMeanStd(dim, device)
        norm.load_state_dict(ckpt["obs_norm"])
    return model, ckpt["features"], norm, ckpt.get("meta", {})
