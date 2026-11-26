"""The N-player engine and views reduce exactly to the 2-player ones."""

import torch

from ludo_rl.afterstate import AfterstateActorCritic, apply_moves, encode
from ludo_rl.gpu_env import VecLudo
from ludo_rl.multi import CELL25, MultiAgent, VecLudoN, apply_moves_view, encode_view


def test_two_player_engine_matches_vecludo():
    n = 256
    torch.manual_seed(1)
    a = VecLudo(n, "cpu")
    a.reset(settle=False)
    torch.manual_seed(1)
    b = VecLudoN(n, 2, "cpu")
    g = torch.Generator().manual_seed(7)
    for _ in range(600):
        mask = a.legal()
        assert torch.equal(mask, b.legal())
        act = torch.multinomial(mask.float() + 1e-9, 1, generator=g).squeeze(1)
        state = torch.get_rng_state()           # both engines must draw the same dice
        a.tick(act, mask)
        torch.set_rng_state(state)
        b.tick(act, mask)
        assert torch.equal(a.pos, b.pos) and torch.equal(a.dice, b.dice) and torch.equal(a.turn, b.turn)
    assert torch.equal(a.winner, b.winner)


def test_two_player_view_and_encoding_match():
    torch.manual_seed(2)
    env = VecLudoN(512, 2, "cpu")
    for _ in range(150):
        mask = env.legal()
        me, rivals, dice = env.view()
        assert torch.equal(rivals[:, 0], env.pos[env.ar, 1 - env.turn])
        bonus = torch.rand(512) < 0.3
        assert torch.allclose(encode_view(me, rivals[:, 0], dice, bonus), encode(me, rivals[:, 0], dice, bonus))
        b, c = mask.nonzero(as_tuple=True)
        for x, y in zip(apply_moves_view(me[b], rivals[b, 0], dice[b], c), apply_moves(me[b], rivals[b, 0], dice[b], c)):
            assert torch.equal(x, y)
        env.tick(torch.multinomial(mask.float() + 1e-9, 1).squeeze(1), mask)


def test_views_place_every_opponent_where_the_engine_has_it():
    torch.manual_seed(3)
    env = VecLudoN(256, 4, "cpu", pieces_out=4)
    for _ in range(300):
        mask = env.legal()
        me, rivals, dice = env.view()
        t = env.turn
        for k in range(3):
            o = (t + k + 1) % 4
            p = env.pos[env.ar, o]
            cell = (p + env.starts[o].unsqueeze(1)) % 52
            mine = (cell - env.starts[t].unsqueeze(1)) % 52
            v = rivals[:, k]
            on = (p >= 0) & (p <= 50)
            seen = torch.where(v == CELL25, torch.full_like(v, 25), (v + 26) % 52)
            assert torch.equal(seen[on], mine[on])
            assert torch.equal(v[~on], p[~on])
        env.tick(torch.multinomial(mask.float() + 1e-9, 1).squeeze(1), mask)
    assert env.captures.sum() > 0


def test_cell25_is_encoded_between_its_neighbours():
    me = torch.tensor([[-1, -1, -1, -1]])
    opp = torch.tensor([[CELL25, -1, -1, -1]])
    e = encode_view(me, opp, torch.zeros(1, 6, dtype=torch.long), torch.zeros(1, dtype=torch.bool))
    assert e[0, 58 + 25] == 0.25 and e[0, 58 + 27] == 0.25 and e[0, 58 + 26] == 0


def test_merged_agent_is_the_policy_with_two_players():
    torch.manual_seed(4)
    model = AfterstateActorCritic(32, 2).eval()
    env = VecLudoN(128, 2, "cpu")
    agent = MultiAgent(model, "merged")
    for _ in range(40):
        mask = env.legal()
        me, rivals, dice = env.view()
        live = mask.any(1)
        a = agent.act(me[live], rivals[live], dice[live], mask[live])
        ref = model.logits(me[live], rivals[live, 0], dice[live], mask[live])
        # ties are broken at random; an untrained net's logits are tiny, hence the tolerance
        assert torch.allclose(ref.gather(1, a.unsqueeze(1)).squeeze(1), ref.max(1).values, atol=1e-5)
        env.tick(torch.multinomial(mask.float() + 1e-9, 1).squeeze(1), mask)


def test_seated_model_starts_as_the_2p_model_and_as_per_opponent_scoring():
    from ludo_rl.multi import SeatedActorCritic, pad_rivals

    torch.manual_seed(5)
    base = AfterstateActorCritic(32, 2).eval()
    for p in base.parameters():                       # make the outputs non-trivial
        p.data.normal_(0, 0.3)
    seated = SeatedActorCritic.from_2p(base).eval()
    per_opponent = MultiAgent(base, "experts")
    for players in (2, 3, 4):
        env = VecLudoN(64, players, "cpu", pieces_out=1)
        for _ in range(60):
            mask = env.legal()
            live = mask.any(1)
            me, rivals, dice = (x[live] for x in env.view())
            riv, present = pad_rivals(rivals)
            out = seated.logits(me, riv, present, dice, mask[live])
            legal = mask[live]
            if players == 2:
                ref = base.logits(me, rivals[:, 0], dice, legal)
                assert torch.allclose(out[legal], ref[legal], atol=1e-5)
                assert torch.allclose(seated.value(me, riv, present, dice), base.value(me, rivals[:, 0], dice), atol=1e-5)
            else:                                     # equal up to a constant per position (softmax-invariant)
                b, c = legal.nonzero(as_tuple=True)
                flat = rivals.reshape(rivals.shape[0], -1)
                me2, opp2, d2, bonus = apply_moves_view(me[b], flat[b], dice[b], c)
                ref = sum(base.actor(encode_view(me2, opp2[:, 4 * k:4 * k + 4], d2, bonus)).squeeze(-1)
                          for k in range(players - 1))
                diff = out[b, c] - ref
                const = torch.zeros(legal.shape[0]).index_reduce_(0, b, diff, "mean", include_self=False)
                assert torch.allclose(diff, const[b], atol=1e-4)
            env.tick(torch.multinomial(mask.float() + 1e-9, 1).squeeze(1), mask)
    assert per_opponent is not None
