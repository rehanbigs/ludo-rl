"""Print what the current Python environment provides for this project.

    python scripts/check_env.py
"""

import importlib
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

print(f"python      {platform.python_version()} ({sys.executable})")
for name, role in [("torch", "required"), ("numpy", "required"), ("tqdm", "required"), ("yaml", "required"),
                   ("pygame", "rendering"), ("imageio", "rendering"), ("matplotlib", "plots"), ("pytest", "tests")]:
    try:
        mod = importlib.import_module(name)
        print(f"{name:11s} {getattr(mod, '__version__', '?'):28s} [{role}]")
    except ImportError:
        print(f"{name:11s} {'MISSING':28s} [{role}]")

try:
    import torch

    cuda = torch.cuda.is_available()
    print(f"cuda        {cuda}" + (f" - {torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda})" if cuda else ""))
except ImportError:
    pass

try:
    from ludo_rl.policies import load_milestone2

    load_milestone2()
    print("milestone2  OK")
except ImportError as exc:
    print(f"milestone2  unavailable: {str(exc).splitlines()[0]}")
