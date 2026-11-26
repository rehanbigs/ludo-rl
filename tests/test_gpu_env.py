"""The batched engine must reproduce the reference engine exactly, given the same dice."""

import random

import torch

from ludo_rl.afterstate import AfterstateActorCritic, AfterstatePolicy, afterstates
from ludo_rl.arena import play_game
from ludo_rl.game import Dice, Ludo
from ludo_rl.gpu_env import VecLudo
from ludo_rl.policies import HeuristicPolicy, RandomPolicy
from ludo_rl.train_gpu import Config, train


def _ref_positions(ref):
    return [[g.position for g in ref.all_gotis[k].gotis] for k in (0, 1)]


def test_vec_engine_matches_reference_move_by_move(monkeypatch):
    torch.manual_seed(0)
    random.seed(0)
    n_moves = 0
    for _ in range(40):
        venv = VecLudo(1, "cpu", record_rolls=True)
        venv.reset()
        log, cursor = venv.roll_log, [0]

        def scripted_roll(self):
            r = log[cursor[0]]
            cursor[0] += 1
            return list(r)

        monkeypatch.setattr(Dice, "roll", scripted_roll)
        ref = Ludo()
        for _ in range(5000):
            while not ref.terminated and not ref.get_action_space():
                ref.step(None)
            if ref.terminated:
                assert bool(venv.done[0]) and int(venv.winner[0]) == int(ref.player_turn)
                break
            assert not bool(venv.done[0])
            assert venv.pos[0].tolist() == _ref_positions(ref)
            assert int(venv.turn[0]) == int(ref.player_turn)
            assert venv.dice[0].tolist() == [ref.roll.count(v) for v in range(1, 7)]

            legal = venv.legal()[0]
            ref_moves = {(ref.roll[d] - 1) * 4 + p for d, p in ref.get_action_space()}
            assert set(legal.nonzero().flatten().tolist()) == ref_moves

            a = random.choice(sorted(ref_moves))
            v, p = a // 4 + 1, a % 4
            me, opp, dice = venv.mover_view()
            me_a, opp_a, _, _ = afterstates(me, opp, dice)
            mover = int(venv.turn[0])

            venv.step(torch.tensor([a]), torch.tensor([True]))
            ref.step((ref.roll.index(v), p))
            n_moves += 1

            # the afterstate the policy scored is the position the engine produced
            assert venv.pos[0, mover].tolist() == me_a[0, a].tolist()
            assert venv.pos[0, 1 - mover].tolist() == opp_a[0, a].tolist()
        else:
            raise AssertionError("game did not end")
    assert n_moves > 1000


def test_afterstate_policy_plays_legally_in_reference_engine():
    random.seed(1)
    torch.manual_seed(1)
    pol = AfterstatePolicy(AfterstateActorCritic(64, 1))

    class Check:
        name = "check"

        def __init__(self, inner):
            self.inner = inner

        def get_action(self, s, space):
            a = self.inner.get_action(s, space)
            assert (a is None and not space) or a in space
            return a

    for _ in range(10):
        play_game(Check(pol), RandomPolicy())
        play_game(HeuristicPolicy(), Check(pol))


def test_gpu_trainer_smoke(tmp_path):
    cfg = Config(name="smoke", runs_dir=str(tmp_path), device="cpu", amp=False, hidden=32, layers=1,
                 num_envs=16, rollout_len=8, total_steps=16 * 8 * 3, minibatch_size=64,
                 pool_every=1, pool_refresh=1, eval_every=2, eval_games=16)
    run = train(cfg)
    for f in ("latest.pt", "best.pt", "metrics.jsonl"):
        assert (run / f).exists()
    pol = AfterstatePolicy.load(run / "best.pt")
    play_game(pol, RandomPolicy())


def test_rollout_credit_assignment_terminal_only_without_shaping():
    from ludo_rl.train_gpu import League, Runner, collect, make_buffers

    torch.manual_seed(0)
    cfg = Config(device="cpu", amp=False, hidden=32, layers=1, num_envs=64, rollout_len=400, shaping=0.0,
                 opponents={"self": 0.0, "pool": 0.0, "heuristic": 0.5, "random": 0.5})
    model = AfterstateActorCritic(32, 1).eval()
    league = League(cfg, model, cfg.num_envs, torch.device("cpu"))
    runner = Runner(cfg, league, torch.device("cpu"))
    buf = make_buffers(cfg.rollout_len, cfg.num_envs, "cpu")
    collect(runner, model, cfg, buf)

    done = buf["done"] > 0
    assert int(done.sum()) == int(runner.games.item()) > 50       # one terminal transition per finished game
    assert torch.all(buf["rew"][~done] == 0)                       # no reward anywhere else
    assert set(buf["rew"][done].tolist()) <= {1.0, -1.0}
    assert int((buf["rew"][done] == 1).sum()) == int(runner.wins.item())
    assert torch.all(buf["valid"][done])                           # terminals sit on learner decisions
    complete = buf["complete"] > 0
    assert torch.all(~complete | buf["valid"])
    # every env has at most one incomplete (truncated) learner transition, at its end
    incomplete = buf["valid"] & ~complete
    assert int(incomplete.sum(0).max()) <= 1


def test_expectimax_policy_plays_legally_and_roll_probs_sum_to_one():
    from ludo_rl.search import ROLL_PROB, ExpectimaxPolicy

    assert abs(float(ROLL_PROB.sum()) - 1) < 1e-9
    random.seed(2)
    torch.manual_seed(2)
    pol = ExpectimaxPolicy(AfterstateActorCritic(32, 1))

    class Check:
        name = "check"

        def get_action(self, s, space):
            a = pol.get_action(s, space)
            assert (a is None and not space) or a in space
            return a

    for _ in range(5):
        play_game(Check(), HeuristicPolicy())
        play_game(RandomPolicy(), Check())


def test_td_targets_sign_flip_and_terminal():
    from ludo_rl.train_td import td_targets

    # one env, moves by players 0,0,1,0(wins); lambda=1 -> pure outcome from each mover's view
    T = 4
    buf = {"val": torch.zeros(T, 1), "valid": torch.ones(T, 1, dtype=torch.bool),
           "term": torch.tensor([[False], [False], [False], [True]]),
           "mover": torch.tensor([[0], [0], [1], [0]])}
    G, train = td_targets(buf, 1.0)
    assert G.flatten().tolist() == [1.0, 1.0, -1.0, 1.0]
    assert train.flatten().tolist() == [True, True, True, False]


def test_td_trainer_smoke_and_value_players(tmp_path):
    from ludo_rl.search import ValuePolicy
    from ludo_rl.train_td import Config as TDConfig, train as td_train

    cfg = TDConfig(name="td", runs_dir=str(tmp_path), device="cpu", amp=False, hidden=32, layers=1,
                   num_envs=16, rollout_len=16, total_steps=16 * 16 * 3, minibatch_size=64, eval_every=2, eval_games=16)
    run = td_train(cfg)
    for search in (False, True):
        pol = ValuePolicy.load(run / "best.pt", search=search)

        class Check:
            name = "check"

            def get_action(self, s, space):
                a = pol.get_action(s, space)
                assert (a is None and not space) or a in space
                return a

        play_game(Check(), HeuristicPolicy())
        play_game(RandomPolicy(), Check())


def test_gpu_trainer_resumes_after_interruption(tmp_path):
    import json as _json

    base = dict(name="res", runs_dir=str(tmp_path), device="cpu", amp=False, hidden=32, layers=1, num_envs=16,
                rollout_len=8, minibatch_size=64, pool_every=1, pool_refresh=1, eval_every=2, eval_games=16,
                resume_every=2)
    run = train(Config(**base, total_steps=16 * 8 * 4))            # 4 updates, resume.pt at 2 and 4
    (run / "DONE").unlink()
    # simulate a crash after update 4 by extending the target and continuing
    train(Config(**base, total_steps=16 * 8 * 6))
    rows = [_json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines()]
    assert [r["update"] for r in rows] == [1, 2, 3, 4, 5, 6]
    assert (run / "DONE").exists()
