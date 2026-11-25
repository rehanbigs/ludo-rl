import json

from ludo_rl import checkpoint
from ludo_rl.train import Config, train


def test_tiny_training_run(tmp_path):
    cfg = Config(
        name="smoke", runs_dir=str(tmp_path), device="cpu",
        total_steps=2 * 4 * 32, num_envs=4, rollout_len=32, epochs=2, minibatches=2,
        phases=[{"until": 128, "opponents": {"heuristic": 1.0}},
                {"until": None, "opponents": {"selfplay": 0.5, "random": 0.5}}],
        eval_every=128, eval_games=4, eval_opponents=["random"], save_every=10**9, random_seat=True,
    )
    run = train(cfg)
    for name in ("config.yaml", "metrics.jsonl", "latest.pt", "best.pt"):
        assert (run / name).exists(), name
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and "eval/random" in rows[0]
    model, features, norm, meta = checkpoint.load(run / "latest.pt")
    assert features == "v2" and norm is not None and meta["step"] == 256

    # resume from the produced checkpoint
    cfg2 = Config(**{**cfg.__dict__, "name": "smoke2", "init_from": str(run / "latest.pt"), "total_steps": 128})
    train(cfg2)
