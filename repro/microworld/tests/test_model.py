import random, torch
from src.model.model import Model, pad_batch
from src.model.judgment import Judgment, CANDIDATES
from src.checks import k1


def _batch():
    from src.world import gen as G
    docs, _, _ = G.gen_stage3(11, n=200)
    return pad_batch([G.to_ids(d.surface()) for d in docs[:8]])


def test_parameter_counts_of_the_series_stage1_model():
    np_ = Model("plain", 0).n_params()
    assert np_["字義"] == 4508 and np_["文法"] == 41088 + 40 * 48 and np_["射影 W_G,W_C"] == 4704
    assert np_["共通 ( 層 A、層 B、入力、LN )"] == 42672 and np_["判断部/汎用部"] == 10311
    assert np_["合計"] == 105203


def test_common_part_initial_values_identical_between_conditions():
    a, b = Model("seed", 3), Model("plain", 3)
    for (n1, p1), (n2, p2) in zip(a.literal.named_parameters(), b.literal.named_parameters()):
        assert torch.equal(p1, p2)
    for m in ("grammar", "common", "W_G", "W_C"):
        for p1, p2 in zip(getattr(a, m).parameters(), getattr(b, m).parameters()):
            assert torch.equal(p1, p2)


def test_k1_wiring_and_positive_controls():
    ids, lens = _batch()
    for kind in ("seed", "plain"):
        r = k1.k1_all(Model(kind, 1), ids, lens)
        assert r["pass"], r
        assert r["rename_logits_equal"]
        pc = k1.positive_controls(kind, ids, lens)
        assert all(v["detected"] for v in pc.values()), pc
        assert pc["P1"]["rename"] is False and pc["P2"]["rename"] is False
        assert pc["P3"]["position"] is False and pc["P4"]["causality"] is False


def test_triangular_solver_matches_forward_substitution():
    ids, lens = _batch()
    m = Model("seed", 2)
    r = k1.k1_solver_agreement(m, ids, lens)
    assert r["ok"], r


def _yes_of_remaining_member(logit_nonmember: float, n_nm: int = 40) -> float:
    nm = torch.sigmoid(torch.tensor(logit_nonmember)).item()
    phi = 1.0 / (0.0 + 1.0 + n_nm * nm)
    zeta = 1.0 - (1.0 * 0.0 + n_nm * nm) / (1.0 + n_nm * nm)
    return phi * zeta


def test_group_readout_values_with_nonmember_density():
    assert abs(_yes_of_remaining_member(-5.0) - 0.62) < 0.01
    assert abs(_yes_of_remaining_member(-3.0) - 0.12) < 0.01


def test_normalization_has_no_parameters_and_fixes_the_norm():
    from src.model.judgment import normalize_input
    h = torch.randn(3, 5, 48) * 7 + 3
    n = normalize_input(h)
    assert torch.allclose(n.mean(-1), torch.zeros(3, 5), atol=1e-5)
    assert torch.allclose(n.norm(dim=-1), torch.full((3, 5), 48 ** 0.5), atol=1e-2)
    assert not any("norm" in k for k, _ in Model("seed", 0).judge.named_parameters())


def test_pointer_logit_scale_with_normalized_input_is_about_0_4():
    m = Model("seed", 0)
    ids, lens = _batch()
    with torch.no_grad():
        a, g, h = m.front(ids)
        from src.model.judgment import normalize_input
        n = normalize_input(h)
        lg = torch.einsum("btk,bsk->bts", m.judge.Wqp(n), m.judge.Wkp(n)) / 16.0
    assert 0.2 < float(lg.std()) < 0.8
