import torch
from tests.test_train import co
from src.model.model import Model
from src.train.acceptance import AcceptanceCycle, BUNDLE, START_AFTER
from src.train.stages import StageTrainer


class Stub:
    def __init__(self, d=0.9, a=0.99):
        self.d, self.a = d, a
        self.calls = 0

    def __call__(self, idx):
        self.calls += 1
        return torch.full((len(idx),), float(self.d)), torch.full((len(idx),), float(self.a))


def cycle(stub, enforce=True, lr=1e-9, window=8, model=None):
    c = co()
    m = model or Model("seed", 0)
    tr = StageTrainer(m, c.stage3, lr, 1000, 0)
    return AcceptanceCycle(tr, c.stage3.acc_pairs, window=window, scorer=stub, enforce=enforce)


def warm(cyc, n=5):
    for _ in range(n):
        cyc.run_bundle()


def test_entry_streak_and_start_after_eight():
    cyc = cycle(Stub())
    cyc.run_bundle(); cyc.run_bundle()
    assert len(cyc.st.listed) == 0 and cyc.st.u8 is None and cyc.st.bundles_active == 0
    cyc.run_bundle()
    assert len(cyc.st.listed) == 8 and cyc.st.u8 == cyc.t.step_i
    assert cyc.st.bundles_active == 1
    s = cyc.summary()
    assert abs(s["r"] - 1 / 3) < 1e-9 and s["u8"] == 3 * BUNDLE


def test_floor_rejects_restores_and_drops_docs_then_recovers():
    stub = Stub()
    cyc = cycle(stub)
    warm(cyc)
    snap = [p.detach().clone() for p in cyc.t.model.parameters()]
    step = cyc.t.step_i
    stub.d = 0.4
    assert cyc.run_bundle() == "reject"
    assert cyc.st.records[-1].reason == "絶対の下限"
    assert all(torch.equal(a, b) for a, b in zip(snap, cyc.t.model.parameters()))
    assert cyc.t.step_i == step and cyc.st.dropped_docs == BUNDLE * 16
    stub.d = 0.9
    assert cyc.run_bundle() == "accept"
    assert cyc.st.consecutive_reject == 0 and cyc.t.step_i == step + BUNDLE


def test_agreement_floor_and_speed_limit():
    stub = Stub()
    cyc = cycle(stub)
    warm(cyc)
    stub.a = 0.85
    assert cyc.run_bundle() == "reject" and cyc.st.records[-1].reason == "絶対の下限"
    stub.a = 0.97
    assert cyc.run_bundle() == "reject" and cyc.st.records[-1].reason == "速度の制限"
    stub.a = 0.985
    assert cyc.run_bundle() == "accept"


def test_stall_after_five_consecutive_rejections():
    stub = Stub()
    cyc = cycle(stub)
    warm(cyc)
    stub.d = 0.1
    res = [cyc.run_bundle() for _ in range(5)]
    assert res == ["reject"] * 4 + ["stall"]


def test_observe_only_never_restores_and_counts_false_rejects():
    stub = Stub()
    cyc = cycle(stub, enforce=False)
    warm(cyc)
    stub.d = 0.1
    step = cyc.t.step_i
    assert cyc.run_bundle() == "observed_reject"
    assert cyc.t.step_i == step + BUNDLE and cyc.st.rejected == 0 and cyc.st.dropped_docs == 0
    s = cyc.summary()
    assert s["would_reject"] == 1 and s["false_reject_rate"] == 1 / s["active_bundles"]
