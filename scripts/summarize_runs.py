"""One-line-per-evaluation summary of train_gpu runs.

    python scripts/summarize_runs.py runs/pilot*
"""

import json
import sys
from pathlib import Path

for run in map(Path, sys.argv[1:]):
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line.strip()]
    last = rows[-1]
    print(f"== {run.name}: update {last['update']}, {last['learner_steps'] / 1e6:.0f}M learner steps, "
          f"{last['time'] / 60:.0f} min, {last.get('learner_sps', 0):,} learner steps/s")
    for r in rows:
        if "eval/heuristic" in r:
            extra = "  ".join(f"{k} {r[k]:.4f}" for k in ("kl", "explained_var", "entropy", "loss") if k in r)
            print(f"   {r['learner_steps'] / 1e6:6.0f}M  vs heuristic {100 * r['eval/heuristic']:5.1f}%  "
                  f"vs random {100 * r['eval/random']:5.1f}%  {extra}")
