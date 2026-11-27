"""Compare a candidate 2-4 player model with the current one before replacing it.

    python -m scripts.compare_multi --new runs/multi_long/best.pt [--old models/ppo_multi.pt] name=cmp

On the GPU, for 2, 3 and 4 players: both models against heuristic and random bots, the
candidate against a table of the current model, and a mixed table with ppo_final. On the CPU,
in parallel: both models against Milestone 2 (2-player), split over several seeded processes.
Results go to runs/<name>/results.txt and results.json; runs/<name>/DONE marks the end, so the
supervisor (scripts/supervise.sh) can run it.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ludo_rl.multi import MultiAgent, play  # noqa: E402
from ludo_rl.policies import load_milestone2  # noqa: E402
from scripts.gpu_tournament import load  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new", required=True)
    ap.add_argument("--old", default="models/ppo_multi.pt")
    ap.add_argument("--final", default="models/ppo_final.pt")
    ap.add_argument("-n", "--games", type=int, default=32768)
    ap.add_argument("--m2-games", type=int, default=2000, help="games per Milestone 2 process")
    ap.add_argument("--m2-procs", type=int, default=5, help="Milestone 2 processes per model")
    ap.add_argument("--m2-only", action="store_true", help="skip the GPU games")
    ap.add_argument("--players", type=int, nargs="+", default=[2, 3, 4], help="player counts for the GPU games")
    ap.add_argument("rest", nargs="*", help="name=<run name>")
    args = ap.parse_args()
    name = next((a.split("=", 1)[1] for a in args.rest if a.startswith("name=")), "compare")
    out = Path("runs") / name
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "results.txt").open("a" if args.m2_only else "w")
    results = {"new": args.new, "old": args.old, "gpu": [], "m2": {}}

    def say(line):
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    m2 = []
    try:
        load_milestone2()
        have_m2 = True
    except Exception as e:  # the course bot is not redistributed
        print(f"no Milestone 2 bot ({e}); skipping it", flush=True)
        have_m2 = False
    if have_m2:
        for tag, path in (("new", args.new), ("old", args.old)):
            for s in range(1, args.m2_procs + 1):
                f = (out / f"m2_{tag}_{s}.txt").open("w")
                m2.append((tag, f, subprocess.Popen(
                    [sys.executable, "-m", "ludo_rl.evaluate", path, "milestone2", "-n", str(args.m2_games),
                     "--seed", str(s), "--quiet"], stdout=f, stderr=subprocess.STDOUT,
                    env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})))   # one core each

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    for n in () if args.m2_only else args.players:
        gpu_games(n, args, dev, results, say)
    m2_results(m2, results, say)
    (out / "results.json").write_text(json.dumps(results, indent=1))
    (out / "DONE").touch()


def gpu_games(n, args, dev, results, say):
    """The GPU games for one player count."""
    new, old, fin = MultiAgent(load(args.new, dev), "learned"), MultiAgent(load(args.old, dev), "learned"), load(args.final, dev)
    for tag, a in (("new", new), ("old", old)):
        for opp in ("heuristic", "random"):
            t0 = time.time()
            r, c = play([a] + [opp] * (n - 1), n, args.games, dev)
            results["gpu"].append({"players": n, "agent": tag, "vs": opp, "win": r[0], "captures": c})
            say(f"{n}p {tag} vs {opp:<9} {100 * r[0]:5.1f}%  ({c:.1f} captures/game, {time.time() - t0:.0f}s)")
    r, _ = play([new] + [old] * (n - 1), n, args.games, dev)
    results["gpu"].append({"players": n, "agent": "new", "vs": "old", "win": r[0], "fair": 1 / n})
    say(f"{n}p new vs {n - 1}x old  {100 * r[0]:5.1f}%  (fair {100 / n:.1f}%)")
    seats = ["new", "old", "ppo_final", "heuristic"][:n]
    agents = {"new": new, "old": old, "ppo_final": MultiAgent(fin, "merged" if n == 2 else "experts"), "heuristic": "heuristic"}
    r, _ = play([agents[s] for s in seats], n, args.games, dev)
    results["gpu"].append({"players": n, "agent": "mixed table", "seats": seats, "win": r})
    say(f"{n}p table " + ", ".join(f"{s} {100 * x:.1f}%" for s, x in zip(seats, r)))


def m2_results(m2, results, say):
    pat = re.compile(r"(\d+)/(\d+) =")
    for tag in ("new", "old"):
        won = played = 0
        for t, f, p in m2:
            if t != tag:
                continue
            p.wait()
            f.close()
            m = pat.search(Path(f.name).read_text())
            if m:
                won, played = won + int(m.group(1)), played + int(m.group(2))
        if played:
            w = won / played
            se = (w * (1 - w) / played) ** 0.5
            results["m2"][tag] = {"won": won, "games": played, "win": w}
            say(f"milestone2 {tag}: {won}/{played} = {100 * w:.1f}% [95% CI {100 * (w - 1.96 * se):.1f}-{100 * (w + 1.96 * se):.1f}]")


if __name__ == "__main__":
    main()
