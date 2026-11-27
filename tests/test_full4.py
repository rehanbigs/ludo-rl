"""The whole-table 4-player network: its input must match the engine's true positions."""

import torch

from ludo_rl.full4 import FULL4_DIM, FullActorCritic, encode_full4, potential_true4, rival_progress
from ludo_rl.multi import VecLudoN, pad_rivals


def _random_positions(games=512, steps=300, seed=0):
    torch.manual_seed(seed)
    env = VecLudoN(games, 4, "cpu")
    for _ in range(steps):
        mask = env.legal()
        a = torch.multinomial(mask.float() + 1e-9, 1).squeeze(1)
        env.tick(a, mask)
        env.reset(env.done)
    return env


def test_rivals_are_encoded_at_their_true_squares_and_progress():
    env = _random_positions()
    me, rivals, dice = env.view()
    riv, _ = pad_rivals(rivals)
    t = env.turn
    for k in range(1, 4):
        true = env.pos[env.ar, (t + k) % 4]                       # rival k's own numbering
        assert torch.equal(rival_progress(riv)[:, k - 1], true)
    enc = encode_full4(me, riv, dice, torch.zeros(env.n, dtype=torch.bool))
    assert enc.shape == (env.n, FULL4_DIM)
    for g in range(64):
        for k in range(1, 4):
            o = int((t[g] + k) % 4)
            expect = torch.zeros(59)
            for p in env.pos[g, o].tolist():
                if p < 0:
                    expect[0] += 0.5
                elif p <= 50:                                     # square in the mover's numbering
                    expect[1 + (int(env.starts[o]) + p - int(env.starts[t[g]])) % 52] += 0.5
                else:
                    expect[53 + p - 51] += 0.5
            assert torch.equal(enc[g, 58 + 59 * (k - 1):58 + 59 * k], expect), (g, k)
        prog = [(env.pos[g, int((t[g] + k) % 4)] + 1).sum().item() / 228 for k in range(1, 4)]
        assert torch.allclose(enc[g, -3:], torch.tensor(prog))
    lead = potential_true4(me, riv)
    mine = (me + 1).sum(1).float()
    best = torch.stack([(env.pos[env.ar, (t + k) % 4] + 1).sum(1) for k in range(1, 4)], 1).max(1).values.float()
    assert torch.allclose(lead, (mine - best) / 228)


def test_full4_policy_scores_only_legal_moves():
    env = _random_positions(games=64, steps=50, seed=1)
    me, rivals, dice = env.view()
    riv, pres = pad_rivals(rivals)
    mask = env.legal()
    m = FullActorCritic(64, 2)
    with torch.no_grad():
        lg = m.logits(me, riv, pres, dice, mask)
        v = m.value(me, riv, pres, dice)
    assert lg.shape == (64, 24) and v.shape == (64,)
    assert torch.all(lg[~mask] == -1e9) and torch.all(lg[mask].abs() < 1e3)
