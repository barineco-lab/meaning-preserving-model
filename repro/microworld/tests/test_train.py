import copy, torch
from src.model.model import Model, pad_batch
from src.train import losses as L
from src.train.stages import StageTrainer, scope_hashes
from src.train.acceptance import AcceptanceCycle, BUNDLE
from src.world.corpus import build_corpus
from src.checks import k4

CO = None
def co():
    global CO
    if CO is None:
        CO = build_corpus(21, n1=300, n2=600, n3=1500, n_acc=64)
    return CO


def test_equivalence_losses_positive_at_init_and_gradient_reaches_scope():
    c = co()
    m = Model("seed", 0)
    for pairs, scope in ((c.stage1.pairs[:16], "字義"), (c.stage2.pairs[:16], "文法")):
        m.zero_grad()
        lx = L.equiv_loss(m, pairs)
        assert lx.item() > 1e-3
        lx.backward()
        g = torch.sqrt(sum((p.grad ** 2).sum() for p in m.scope_params()[scope] if p.grad is not None))
        assert g.item() > 1e-4


def test_exchange_loss_zero_when_values_come_from_the_same_run_and_positive_for_other_run():
    c = co()
    m = Model("seed", 0)
    ids_a, len_a = pad_batch([list(c.stage3.pairs[0][0])])
    z, pub = m(ids_a, len_a)
    dm = torch.zeros(1, ids_a.shape[1], dtype=torch.bool); dm[0, 3:6] = True
    z2, _ = m(ids_a, len_a, override=(pub, dm))
    assert torch.allclose(z, z2, atol=1e-5)
    lx = L.exchange_loss(m, [(p[0], p[1]) for p in c.stage3.pairs[:8]])
    assert lx.item() > 1e-3


def test_exchange_changes_output_in_both_conditions():
    c = co()
    for kind in ("seed", "plain"):
        m = Model(kind, 0)
        d, a = L.pair_scores(m, [(p[0], p[1]) for p in c.stage3.pairs[:16]])
        assert torch.isfinite(d).all() and torch.isfinite(a).all()


def test_stage_locality_and_positive_controls():
    r = k4.k4_all("seed", co())
    assert r["pass_"]
    assert all(v["detected"] for v in r["positive_controls"].values())


def test_acceptance_cycle_accepts_restores_and_stalls():
    c = co()
    m = Model("seed", 0)
    tr = StageTrainer(m, c.stage3, 1e-3, 100, 0)
    cyc = AcceptanceCycle(tr, c.stage3.acc_pairs, window=8)
    before = [p.detach().clone() for p in m.parameters()]
    assert cyc.run_bundle() == "accept"
    cyc.check = lambda: (False, "強制", {})
    snap = [p.detach().clone() for p in m.parameters()]
    res = [cyc.run_bundle() for _ in range(5)]
    assert res[-1] == "stall" and res[:-1] == ["reject"] * 4
    after = [p.detach() for p in m.parameters()]
    assert all(torch.equal(a, b) for a, b in zip(snap, after))
    assert cyc.st.dropped_docs == 5 * BUNDLE * 16
