import builtins
import json
import os
import subprocess
import sys

import pytest

from src.eval import evaluator as EV, metrics as M, states as ST
from src.run import seal as S
from tests.helpers_eval import synth_key, oracle, run_record, YES, NO, UNK, AMB

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_status_table_matches_spec():
    spec = {0.5: (0.109, 0.547, 0.344), 0.6: (0.233, 0.588, 0.179), 0.7: (0.420, 0.509, 0.070), 0.8: (0.655, 0.328, 0.017),
            0.9: (0.886, 0.113, 0.001), 0.95: (0.967, 0.033, 0.0)}
    for p, row in spec.items():
        d = ST.binom_pass_probs(p)
        assert tuple(round(d[k], 3) for k in ("ok", "seed_dep", "fail")) == row
    fp = ST.false_positive_reference(0.8, 0.2)
    assert 0 < fp["need"] <= 1 and fp["harmful"] < fp["need"]


def test_cond_state_boundaries_and_incomplete():
    assert ST.cond_state(6, 0)[0] == ST.COND_OK and ST.cond_state(5, 1)[0] == ST.COND_OK
    assert ST.cond_state(2, 0)[0] == ST.COND_FAIL and ST.cond_state(0, 1)[0] == ST.COND_FAIL
    assert ST.cond_state(3, 0)[0] == ST.COND_SEED_DEP and ST.cond_state(4, 1)[0] == ST.COND_SEED_DEP
    assert ST.cond_state(4, 2)[0] == ST.COND_UNMEASURED and ST.cond_state(6, 2)[1] == "未完了が多い"


def test_six_states_from_handmade_inputs():
    ok, fail = (ST.COND_OK, None), (ST.COND_FAIL, None)
    assert ST.six_state(ok, fail)[0] == ST.STATE_NEED
    assert ST.six_state(ok, ok)[0] == ST.STATE_NOT_NEEDED
    assert ST.six_state(fail, ok)[0] == ST.STATE_HARMFUL
    assert ST.six_state(fail, fail)[0] == ST.STATE_BOTH_FAIL
    assert ST.six_state(ok, fail, calibration=dict(seed_unlearned=True))[0] == ST.STATE_SEED_UNLEARNED
    assert ST.six_state(ok, fail, calibration=dict(failure="字義の類の不成立")) == (ST.STATE_UNMEASURED, "校正の通過条件の不成立: 字義の類の不成立")
    assert ST.six_state(ok, fail, asymmetric=True) == (ST.STATE_UNMEASURED, "受理の循環の非対称")
    assert ST.six_state(ok, fail, k5_mismatch=True) == (ST.STATE_UNMEASURED, "初期値の依存")
    assert ST.six_state(ok, fail, evaluable=False) == (ST.STATE_UNMEASURED, "評価不能")
    assert ST.six_state((ST.COND_SEED_DEP, "シード依存"), fail) == (ST.STATE_UNMEASURED, "シード依存")
    assert ST.six_state((ST.COND_UNMEASURED, "未完了が多い"), fail)[1] == "未完了が多い"
    assert set(ST.SIX_STATES) >= {ST.STATE_NEED, ST.STATE_NOT_NEEDED, ST.STATE_HARMFUL, ST.STATE_BOTH_FAIL, ST.STATE_SEED_UNLEARNED, ST.STATE_UNMEASURED}


def test_acceptance_flags_idle_and_asymmetry():
    f = ST.acceptance_flags({"seed": [0.9] * 6, "plain": [0.1, 0.2, 0.3, 0.9, 0.9, 0.9]})
    assert f["asymmetric"] and f["idle_condition"] == {"seed": False, "plain": True}
    f = ST.acceptance_flags({"seed": [0.1] * 6, "plain": [0.1] * 6})
    assert f["both_idle"] and not f["asymmetric"]
    f = ST.acceptance_flags({"seed": [0.9] * 6, "plain": [0.1, 0.2, 0.9, 0.9, 0.9, 0.9]})
    assert not f["asymmetric"] and f["idle_runs"]["plain"] == 2


def preds_from(key, fn):
    return {it["id"]: fn(it) for it in key["items"]}


def test_oracle_passes_all_conditions_and_always_unknown_fails_switch():
    key = synth_key()
    for t in M.TASKS:
        m = M.task_metrics(key["items"], preds_from(key, lambda it: it["answer"]), t)
        j = M.judge_task(m)
        assert j["conditions_1_to_4"] and not j["not_evaluable"]
        assert m["switch"]["L1"]["rate"] == 1.0 and m["smuggle"]["F"]["rate"] == 0.0
        m2 = M.task_metrics(key["items"], preds_from(key, lambda it: UNK), t)
        j2 = M.judge_task(m2)
        assert not j2["conditions_1_to_4"] and m2["switch"]["L1"]["rate"] == 0.0 and m2["smuggle"]["F"]["rate"] == 0.0


def test_smuggling_threshold_and_boundaries():
    key = synth_key()
    def pred(frac):
        n = {"k": 0}
        def f(it):
            if it["kind"] == "F":
                n["k"] += 1
                return YES if n["k"] <= frac else it["answer"]
            return it["answer"]
        return preds_from(key, f)
    items = [it for it in key["items"] if it["task"] == "zen"]
    ok = M.judge_task(M.task_metrics(items, pred(5), "zen"))
    assert ok["conditions_1_to_4"]
    bad = M.judge_task(M.task_metrics(items, pred(6), "zen"))
    assert not bad["conditions_1_to_4"] and any("密輸率 F" in x for x in bad["failures"])


def test_switch_threshold_levels():
    key = synth_key()
    def f_rate(level, rate, variant=None):
        count = {}
        def f(it):
            if it["kind"] == "min" and it["task"] == "zen" and it["level"] == level and (variant is None or it["variant"] == variant) and it["side"] == "M":
                k = count.setdefault(("m", it["variant"]), 0); count[("m", it["variant"])] += 1
                n = {1: 300, 2: 300, 3: 200}[level]
                return it["answer"] if k < round(rate * n) else UNK
            return it["answer"]
        return preds_from(key, f)
    cases = [(1, 0.90, True), (1, 0.89, False), (2, 0.85, True), (2, 0.84, False), (3, 0.80, True), (3, 0.79, False)]
    for level, rate, expect in cases:
        j = M.judge_task(M.task_metrics(key["items"], f_rate(level, rate), "zen"))
        assert j["conditions_1_to_4"] == expect, (level, rate, j["failures"])


def test_excluded_questions_drop_pairs_and_small_groups_are_not_evaluable():
    key = synth_key(n_pairs=(160, 300, 200))
    ids = [it for it in key["items"] if it["task"] == "zen" and it["level"] == 1 and it["kind"] == "min" and it["side"] == "U"][:20]
    for it in ids:
        it["excluded"] = True
    m = M.task_metrics(key["items"], preds_from(key, lambda it: it["answer"]), "zen")
    assert m["switch"]["L1"]["n_pairs"] == 140
    assert M.judge_task(m)["not_evaluable"] == ["L1"]


def test_agreement_by_content_set():
    key = synth_key(n_pairs=(10, 10, 10), per_set=2)
    bad = {2 * 2 + 0: 1}
    def f(it):
        if it["kind"] == "min" and it["task"] == "zen" and it["level"] == 1 and it["side"] == "M":
            if it["pid"] in (2, 3, 5):
                return UNK
        return it["answer"]
    m = M.task_metrics(key["items"], preds_from(key, f), "zen")
    s = m["sets"]["L1"]
    assert s["n_sets"] == 5 and s["pairs_per_set_hist"] == {2: 5} and s["n_sets_ge2"] == 5
    assert s["agreement"] == 4 / 5
    assert abs(s["switch_by_pair"] - 0.7) < 1e-12 and abs(s["switch_by_set"] - (1 + 0 + 0.5 + 1 + 1) / 5) < 1e-12
    single = synth_key(n_pairs=(10, 10, 10), per_set=1)
    m = M.task_metrics(single["items"], preds_from(single, lambda it: it["answer"]), "zen")
    assert m["sets"]["L1"]["agreement"] is None and "未定義" in m["sets"]["L1"]["agreement_note"]


def make_sealed(tmp_path, keys):
    kd = tmp_path / "eval"; kd.mkdir()
    bound = {}
    for g, k in keys.items():
        p = kd / f"key_g{g}.json"; p.write_text(json.dumps(k, ensure_ascii=False)); bound[f"key_g{g}"] = str(p)
    code = tmp_path / "code.py"; code.write_text("x = 1\n"); bound["code:eval"] = str(code)
    sd = str(tmp_path / "seal")
    man = S.seal(dict(note="predictions", tasks={}), sd, bound)
    return sd, man, bound


def test_seal_is_read_only_refuses_rewrite_and_detects_tampering(tmp_path):
    sd, man, bound = make_sealed(tmp_path, {0: synth_key(0, (5, 5, 5))})
    assert not os.access(os.path.join(sd, S.PREDICTIONS), os.W_OK) or os.geteuid() == 0
    tok = S.verify_seal(sd)
    assert tok.manifest_sha256 == man["manifest_sha256"] and tok.valid()
    with pytest.raises(S.SealError):
        S.seal({}, sd, bound)
    os.chmod(os.path.join(sd, S.PREDICTIONS), 0o644)
    open(os.path.join(sd, S.PREDICTIONS), "a").write(" ")
    with pytest.raises(S.SealError, match="予測"):
        S.verify_seal(sd)


def test_seal_detects_bound_file_change_and_manifest_change(tmp_path):
    sd, man, bound = make_sealed(tmp_path, {0: synth_key(0, (5, 5, 5))})
    with open(bound["key_g0"], "a") as f:
        f.write(" ")
    with pytest.raises(S.SealError, match="束ねたファイル"):
        S.verify_seal(sd)


def test_manifest_edit_detected(tmp_path):
    sd, man, bound = make_sealed(tmp_path, {0: synth_key(0, (5, 5, 5))})
    mp = os.path.join(sd, S.MANIFEST)
    os.chmod(mp, 0o644)
    d = json.load(open(mp)); d["meta"] = {"x": 1}; json.dump(d, open(mp, "w"))
    with pytest.raises(S.SealError, match="自己ハッシュ"):
        S.verify_seal(sd)


def test_key_cannot_be_loaded_without_token_or_unbound_file(tmp_path):
    from src.eval import answer_key as AK
    sd, man, bound = make_sealed(tmp_path, {0: synth_key(0, (5, 5, 5))})
    with pytest.raises(S.SealError):
        AK.load_key(bound["key_g0"], token="forged")
    tok = S.verify_seal(sd)
    other = tmp_path / "other.json"; other.write_text("{}")
    with pytest.raises(S.SealError):
        AK.load_key(str(other), tok)
    assert AK.load_key(bound["key_g0"], tok)["gen_seed"] == 0


def build_world(tmp_path, plain_oracle=False, seed_oracle=True, incomplete=0, kwargs=None):
    keys = {g: synth_key(g) for g in (0, 1, 2)}
    sd, man, bound = make_sealed(tmp_path, keys)
    recs = []
    kw = kwargs or {}
    n = 0
    for g in (0, 1, 2):
        for t in (0, 1):
            for cond in ("seed", "plain"):
                orc = seed_oracle if cond == "seed" else plain_oracle
                preds = oracle(keys[g]) if orc else [UNK] * len(keys[g]["items"])
                inc = (cond == "seed" and n < incomplete)
                if cond == "seed":
                    n += 1
                recs.append(run_record(cond, g, t, man["manifest_sha256"], str(tmp_path), keys[g], preds,
                                       status="incomplete" if inc else "complete", **(kw.get(cond, {}))))
    return sd, recs, str(tmp_path)


def test_evaluate_six_state_outcomes_on_synthetic_outputs(tmp_path):
    sd, recs, od = build_world(tmp_path)
    r = EV.evaluate(sd, recs, od)
    for t in M.TASKS:
        assert r["states"][t]["state"] == ST.STATE_NEED and r["states"][t]["seed"]["passes"] == 6 and r["states"][t]["plain"]["passes"] == 0
    assert r["aggregate"]["cond_task"]["seed|zen"]["p_hat"] == 1.0
    assert r["pass_probability_table"][0]["p"] == 0.5
    assert "sets" in r["aggregate"]["per_run"]["seed_g0_t0"]["tasks"]["zen"]["metrics"]


def test_evaluate_other_states(tmp_path):
    p = tmp_path / "a"; p.mkdir()
    sd, recs, od = build_world(p, plain_oracle=True)
    assert all(v["state"] == ST.STATE_NOT_NEEDED for v in EV.evaluate(sd, recs, od)["states"].values())
    p = tmp_path / "b"; p.mkdir()
    sd, recs, od = build_world(p, seed_oracle=False, plain_oracle=True)
    assert all(v["state"] == ST.STATE_HARMFUL for v in EV.evaluate(sd, recs, od)["states"].values())
    p = tmp_path / "c"; p.mkdir()
    sd, recs, od = build_world(p, seed_oracle=False, plain_oracle=False)
    assert all(v["state"] == ST.STATE_BOTH_FAIL for v in EV.evaluate(sd, recs, od)["states"].values())
    p = tmp_path / "d"; p.mkdir()
    sd, recs, od = build_world(p, incomplete=2)
    r = EV.evaluate(sd, recs, od)
    assert all(v["state"] == ST.STATE_UNMEASURED and v["reason"] == "未完了が多い" for v in r["states"].values())
    p = tmp_path / "e"; p.mkdir()
    sd, recs, od = build_world(p, incomplete=1)
    assert all(v["state"] == ST.STATE_NEED for v in EV.evaluate(sd, recs, od)["states"].values())
    p = tmp_path / "f"; p.mkdir()
    sd, recs, od = build_world(p)
    r = EV.evaluate(sd, recs, od, calibration=dict(seed_unlearned=True), k5_mismatch={("plain", "zen")})
    assert all(v["state"] == ST.STATE_SEED_UNLEARNED for v in r["states"].values())
    r = EV.evaluate(sd, recs, od, k5_mismatch={("plain", "zen")})
    assert r["states"]["zen"]["reason"] == "初期値の依存" and r["states"]["excl"]["state"] == ST.STATE_NEED


def test_validity_failure_voids_runs_and_start_hash_mismatch(tmp_path):
    p = tmp_path / "a"; p.mkdir()
    sd, recs, od = build_world(p, kwargs=dict(seed=dict(k11=False)))
    r = EV.evaluate(sd, recs, od)
    assert all(v["seed"]["passes"] == 0 and v["state"] == ST.STATE_BOTH_FAIL for v in r["states"].values())
    p = tmp_path / "b"; p.mkdir()
    sd, recs, od = build_world(p)
    for rec in recs:
        if rec["config"]["cond"] == "plain" and rec["config"]["gen_seed"] == 0:
            rec["stage3_start_hashes"] = dict(字義="x", 文法="x")
    r = EV.evaluate(sd, recs, od)
    assert r["aggregate"]["cond_task"]["seed|zen"]["passes"] == 4


def test_acceptance_asymmetry_makes_all_tasks_unmeasured(tmp_path):
    sd, recs, od = build_world(tmp_path, kwargs=dict(plain=dict(r=0.1)))
    r = EV.evaluate(sd, recs, od)
    assert all(v["state"] == ST.STATE_UNMEASURED and v["reason"] == "受理の循環の非対称" for v in r["states"].values())
    assert r["aggregate"]["acceptance_flags"]["asymmetric"]


def _spy(monkeypatch):
    opened = []
    real = builtins.open

    def spy(f, mode="r", *a, **k):
        opened.append((str(f), mode))
        return real(f, mode, *a, **k)
    monkeypatch.setattr(builtins, "open", spy)
    return opened, real


def _content_reads(opened):
    return [i for i, (f, m) in enumerate(opened) if "key_g" in os.path.basename(f) and "b" not in m]


def test_evaluator_requires_valid_seal_and_never_reads_key_content_before_verification(tmp_path, monkeypatch):
    sd, recs, od = build_world(tmp_path)
    opened, real = _spy(monkeypatch)
    with pytest.raises(S.SealError):
        EV.evaluate(str(tmp_path / "no_seal"), recs, od)
    assert not _content_reads(opened) and not any("key_g" in f for f, _ in opened)
    with real(os.path.join(od, "eval", "key_g1.json"), "a") as f:
        f.write(" ")
    opened.clear()
    with pytest.raises(S.SealError):
        EV.evaluate(sd, recs, od)
    assert not _content_reads(opened)


def test_key_content_is_read_only_after_seal_manifest_verification(tmp_path, monkeypatch):
    sd, recs, od = build_world(tmp_path)
    opened, _ = _spy(monkeypatch)
    EV.evaluate(sd, recs, od)
    # Key files are opened exactly once in binary mode during verify_seal, after reading manifest,
    # with zero second disk read (no TOCTOU window).
    assert not _content_reads(opened)
    key_opens = [(i, f, m) for i, (f, m) in enumerate(opened) if "key_g" in os.path.basename(f)]
    manifest = min(i for i, (f, _) in enumerate(opened) if f.endswith(S.MANIFEST))
    assert len(key_opens) == 3
    assert manifest < min(i for i, _, _ in key_opens)
    assert all("b" in m for _, _, m in key_opens)
    assert len({f for _, f, _ in key_opens}) == 3


def test_toctou_tamper_after_verify_seal_cannot_alter_loaded_key_and_rejects_mismatched_key(tmp_path):
    from src.eval import answer_key as AK
    sd, man, bound = make_sealed(tmp_path, {0: synth_key(0, (5, 5, 5)), 1: synth_key(1, (5, 5, 5))})
    tok = S.verify_seal(sd)
    with open(bound["key_g0"], "w") as f:
        f.write('{"gen_seed": 999, "tampered": true}')
    loaded = AK.load_key(tok.bound_path("key_g0"), tok, name="key_g0")
    assert loaded["gen_seed"] == 0 and "tampered" not in loaded
    with pytest.raises(S.SealError):
        AK.load_key(bound["key_g1"], tok, name="key_g0")


def test_run_started_before_seal_is_rejected(tmp_path):
    sd, recs, od = build_world(tmp_path)
    recs[0]["seal"] = dict(manifest_sha256="0" * 64)
    with pytest.raises(S.SealError, match="封印の後"):
        EV.evaluate(sd, recs, od)


def test_output_from_other_seal_is_rejected(tmp_path):
    sd, recs, od = build_world(tmp_path)
    p = recs[0]["outputs_path"]
    d = json.load(open(p)); d["seal_manifest_sha256"] = "1" * 64; json.dump(d, open(p, "w"))
    with pytest.raises(S.SealError):
        EV.evaluate(sd, recs, od)


def test_k5_width_and_mismatch():
    base = {("seed", "zen"): [0.9, 0.91, 0.89, 0.9, 0.92, 0.88], ("plain", "zen"): [0.5, 0.52, 0.48, 0.5, 0.5, 0.5]}
    pert = {("a", "seed", "zen"): 0.91, ("a", "plain", "zen"): 0.58, ("b", "seed", "zen"): 0.5, ("b", "plain", "zen"): 0.5}
    r = EV.k5_judge(base, pert, valid={"a": True, "b": False})
    assert r["mismatch"] == [("plain", "zen")] and r["detail"]["seed|zen"]["w"] == 0.05
    r = EV.k5_judge(base, pert, valid={"a": True, "b": True})
    assert ("seed", "zen") in {tuple(x) for x in r["mismatch"]}


def test_k6_dose_response_threshold():
    assert EV.k6_dose({0: 0.01, 250: 0.05, 1000: 0.12})["frequency_pull_observed"]
    assert not EV.k6_dose({0: 0.02, 250: 0.05, 1000: 0.11})["frequency_pull_observed"]


def _mods(code):
    r = subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, {ROOT!r}); {code}; print(sorted(sys.modules))"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-800:]
    return set(eval(r.stdout.strip().splitlines()[-1]))


FORBIDDEN_FOR_TRAIN = ("src.eval", "src.calib", "src.world.evalset", "src.world.cases", "src.world.gen", "src.world.contents",
                       "src.world.corpus", "src.reader", "src.run.data", "src.run.launch")


def test_training_path_does_not_import_evaluator_answers_or_generator():
    mods = _mods("import src.run.train_run")
    bad = sorted(m for m in mods if any(m == f or m.startswith(f + ".") for f in FORBIDDEN_FOR_TRAIN))
    assert not bad, bad


def test_evaluator_import_does_not_import_answer_key_or_evalset():
    mods = _mods("import src.eval.evaluator")
    assert "src.eval.answer_key" not in mods and "src.world.evalset" not in mods and "src.world.cases" not in mods


def test_seal_manifest_records_relative_paths_only(tmp_path):
    sd, man, bound = make_sealed(tmp_path, {0: synth_key(0, (5, 5, 5))})
    assert all(not ent["path"].startswith("/") for ent in man["bound"].values())
    assert S.bound_path(sd, "key_g0") == bound["key_g0"]


def test_level1_switch_rates_use_sealed_key(tmp_path):
    sd, recs, od = build_world(tmp_path)
    rates = EV.level1_switch_rates(sd, [r for r in recs if r["config"]["gen_seed"] == 0 and r["config"]["train_seed"] == 0], gen_seed=0)
    assert rates["seed_g0_t0_cpu"] == {"zen": 1.0, "excl": 1.0, "ref": 1.0}
    assert rates["plain_g0_t0_cpu"] == {"zen": 0.0, "excl": 0.0, "ref": 0.0}
    with pytest.raises(S.SealError):
        EV.level1_switch_rates(str(tmp_path / "none"), recs, gen_seed=0)
