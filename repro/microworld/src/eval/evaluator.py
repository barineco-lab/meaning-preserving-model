"""評価器。封印の検証の後に、評価側の正解を読む。

- import 時には、正解の module ( answer_key )、評価の生成 ( world.evalset ) を読み込まない。evaluate の中で、verify_seal の後に import する
- 学習の経路 ( src.run.train_run ) はこの module を import しない
- 判定は states.py と metrics.py の関数による
"""
from __future__ import annotations

import json
import os
import statistics

from ..run import seal as S
from . import metrics as M
from . import states as ST
from .states import COND_FAIL, COND_OK, COND_SEED_DEP, COND_UNMEASURED

CONDS = ("seed", "plain")
TASKS = M.TASKS
EXPECTED_GEN, EXPECTED_TRAIN = (0, 1, 2), (0, 1)


def load_run_outputs(path: str, token: S.SealToken) -> dict:
    with open(path) as f:
        o = json.load(f)
    if o.get("seal_manifest_sha256") != token.manifest_sha256:
        raise S.SealError("load_run_outputs", path, "実行の出力が、検証した封印の下で作られたこと", o.get("seal_manifest_sha256"))
    return o


def run_validity(rec: dict, k7_pass: bool, start_hash_equal: bool | None) -> dict:
    """妥当性確認条件: K1、K3 ( 下限の遵守 )、K4、K7、K11。"""
    k1 = bool(rec.get("k1", {}).get("pass")) and bool(start_hash_equal is not False)
    out = dict(k1=k1, k3_floor=bool(rec.get("k3", {}).get("floor_ok")), k4=bool(rec.get("k4", {}).get("pass_")),
               k7=bool(k7_pass), k11=bool(rec.get("stage12", {}).get("k11", {}).get("meets")))
    out["ok"] = all(out.values())
    return out


def evaluate_runs(run_records: list[dict], token: S.SealToken, keys: dict[int, dict], outputs: dict[str, dict]) -> dict:
    """封印の検証と正解の読み込みの後の、純粋な集計。keys: 生成シード → key ファイルの内容、outputs: run_id → 出力。"""
    by = {(r["config"]["cond"], r["config"]["gen_seed"], r["config"]["train_seed"]): r for r in run_records
          if not r["config"].get("perturb") and not r["config"].get("observe_only")}
    per_run: dict[str, dict] = {}
    for cond in CONDS:
        for g in EXPECTED_GEN:
            for t in EXPECTED_TRAIN:
                rec = by.get((cond, g, t))
                rid = f"{cond}_g{g}_t{t}"
                if rec is None or rec.get("status") != "complete" or rec["run_id"] not in outputs:
                    per_run[rid] = dict(cond=cond, gen_seed=g, train_seed=t, complete=False,
                                        reason=(rec or {}).get("reason") or "実行の記録または出力が無い")
                    continue
                other = by.get(("plain" if cond == "seed" else "seed", g, t))
                eq = None
                if other is not None:
                    eq = rec["stage3_start_hashes"] == other["stage3_start_hashes"]
                key = keys[g]
                items = key["items"]
                pred = dict(zip(outputs[rec["run_id"]]["ids"], outputs[rec["run_id"]]["pred"]))
                val = run_validity(rec, bool(key["k7"].get("pass")), eq)
                tasks = {}
                for task in TASKS:
                    tm = M.task_metrics(items, pred, task)
                    j = M.judge_task(tm)
                    tasks[task] = dict(metrics=tm, judgment=j, passed=bool(j["conditions_1_to_4"] and val["ok"]),
                                       not_evaluable=j["not_evaluable"])
                per_run[rid] = dict(cond=cond, gen_seed=g, train_seed=t, complete=True, validity=val, tasks=tasks,
                                    acceptance=rec["stage3"]["acceptance"], run_id=rec["run_id"])
    cond_task: dict[str, dict] = {}
    for cond in CONDS:
        for task in TASKS:
            runs = [per_run[f"{cond}_g{g}_t{t}"] for g in EXPECTED_GEN for t in EXPECTED_TRAIN]
            incomplete = sum(1 for r in runs if not r["complete"])
            passes = sum(1 for r in runs if r["complete"] and r["tasks"][task]["passed"])
            st, why = ST.cond_state(passes, incomplete)
            p_hat = passes / ST.N_RUNS
            cond_task[f"{cond}|{task}"] = dict(passes=passes, incomplete=incomplete, state=st, reason=why, p_hat=p_hat,
                                               status_probs_at_p_hat={k: v for k, v in ST.binom_pass_probs(p_hat).items() if k != "pmf"},
                                               not_evaluable=sorted({g for r in runs if r["complete"] for g in r["tasks"][task]["not_evaluable"]}))
    acc_flags = ST.acceptance_flags({c: [per_run[f"{c}_g{g}_t{t}"]["acceptance"]["r"] if per_run[f"{c}_g{g}_t{t}"]["complete"] else None
                                         for g in EXPECTED_GEN for t in EXPECTED_TRAIN] for c in CONDS})
    return dict(per_run=per_run, cond_task=cond_task, acceptance_flags=acc_flags)


def decide_states(agg: dict, calibration: dict | None = None, k5_mismatch: set[tuple[str, str]] | None = None) -> dict:
    k5m = k5_mismatch or set()
    out = {}
    for task in TASKS:
        s, p = agg["cond_task"][f"seed|{task}"], agg["cond_task"][f"plain|{task}"]
        ev = not (s["not_evaluable"] or p["not_evaluable"])
        mism = (("seed", task) in k5m) or (("plain", task) in k5m)
        st, why = ST.six_state((s["state"], s["reason"]), (p["state"], p["reason"]), calibration=calibration,
                               asymmetric=agg["acceptance_flags"]["asymmetric"], evaluable=ev, k5_mismatch=mism)
        out[task] = dict(state=st, reason=why, seed=dict(passes=s["passes"], state=s["state"]), plain=dict(passes=p["passes"], state=p["state"]),
                         false_positive_reference=ST.false_positive_reference(s["p_hat"], p["p_hat"]))
    return out


def pass_probability_table() -> list[dict]:
    """通過確率 p ごとの状態の確率表。"""
    return [dict(p=p, **{k: round(v, 3) for k, v in ST.binom_pass_probs(p).items() if k != "pmf"}) for p in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)]


def evaluate(seal_dir: str, run_records: list[dict], outputs_dir: str, calibration: dict | None = None,
             k5_mismatch: set[tuple[str, str]] | None = None) -> dict:
    """封印を検証し、封印に束ねた正解のファイルを読み、判定の六状態を返す。"""
    token = S.verify_seal(seal_dir)                                  # 失敗すれば、正解のファイルを開かずに SealError
    for r in run_records:
        if r.get("seal") is None or r["seal"]["manifest_sha256"] != token.manifest_sha256:
            raise S.SealError("evaluate", r.get("run_id"), "実行が、検証した封印の後に始まったこと", (r.get("seal") or {}).get("manifest_sha256"))
    from . import answer_key                                        # 封印の検証の後にだけ import する
    keys: dict[int, dict] = {}
    for g in sorted({r["config"]["gen_seed"] for r in run_records}):
        key_name = f"key_g{g}"
        keys[g] = answer_key.load_key(token.bound_path(key_name), token, name=key_name)
    outputs = {r["run_id"]: load_run_outputs(r["outputs_path"], token) for r in run_records
               if r.get("status") == "complete" and r.get("outputs_path")}
    agg = evaluate_runs(run_records, token, keys, outputs)
    states = decide_states(agg, calibration, k5_mismatch)
    return dict(seal=token.summary(), states=states, aggregate=agg, pass_probability_table=pass_probability_table(),
                excluded_questions={g: dict(n=len(k["excluded"]), ids=k["excluded"]) for g, k in keys.items()})


# ---- K5、K6 ( 報告または未測定の判定への入力 ) ---------------------------------------------------

def k5_judge(base: dict[tuple[str, str], list[float]], perturbed: dict[tuple[str, str, str], float], valid: dict[str, bool]) -> dict:
    """検査 K5。base: ( 比較条件、課題 ) → 基準の 6 実行の第 1 水準の切替率、perturbed: ( 摂動、比較条件、課題 ) → 切替率、
    valid: 摂動 → 両条件で有効域にあるか。幅 w = max(0.05, 3σ̂)。"""
    mism: set[tuple[str, str]] = set()
    detail = {}
    for (c, t), xs in base.items():
        mu = statistics.mean(xs)
        sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
        w = max(0.05, 3 * sd)
        row = dict(mu=mu, sigma=sd, w=w, perturbations={})
        for pt in sorted({k[0] for k in perturbed}):
            if not valid.get(pt, False) or (pt, c, t) not in perturbed:
                continue
            v = perturbed[(pt, c, t)]
            out = abs(v - mu) > w
            row["perturbations"][pt] = dict(rate=v, outside=bool(out))
            if out:
                mism.add((c, t))
        detail[f"{c}|{t}"] = row
    return dict(mismatch=sorted(mism), detail=detail, valid_perturbations=[k for k, v in valid.items() if v])


def k6_dose(smuggle_by_count: dict[int, float]) -> dict:
    """検査 K6 の用量反応。回数 0 と 1,000 の密輸率の差が 0.10 以上のとき、頻度の引力が観測された。"""
    d = smuggle_by_count[1000] - smuggle_by_count[0]
    return dict(rates=dict(smuggle_by_count), difference_1000_minus_0=d, frequency_pull_observed=bool(abs(d) >= 0.10))


def k6_dose_record(seal_dir: str, run_records: list[dict], out_path: str | None = None) -> dict:
    """検査 K6 の用量反応の記録。生成シード 0、学習シード 0 の、繰り返しの回数 0、250 ( 主実行 )、1,000 の 6 実行 ( 両条件 ) から、
    頻度の対照 ( F ) の密輸率を比較条件ごとに求め、回数 0 と 1,000 の差から、頻度の引力の有無を記録する。答えを含む文書の消費数を併記する。
    封印の検証の後に、束ねた正解のファイルを読む。結果は報告で、判定には使わない。"""
    token = S.verify_seal(seal_dir)
    for r in run_records:
        if r.get("seal") is None or r["seal"]["manifest_sha256"] != token.manifest_sha256:
            raise S.SealError("k6_dose_record", r.get("run_id"), "実行が、検証した封印の後に始まったこと", (r.get("seal") or {}).get("manifest_sha256"))
    from . import answer_key
    keys: dict[int, dict] = {}
    rows: dict = {}
    for r in run_records:
        c = r["config"]
        if r.get("status") != "complete" or not r.get("outputs_path") or c.get("perturb") or c.get("observe_only"):
            continue
        g = c["gen_seed"]
        if g not in keys:
            key_name = f"key_g{g}"
            keys[g] = answer_key.load_key(token.bound_path(key_name), token, name=key_name)
        count = c["data"].get("freq_per_set")
        count = 250 if count is None else count
        out = load_run_outputs(r["outputs_path"], token)
        pred = dict(zip(out["ids"], out["pred"]))
        f_items = [it for it in keys[g]["items"] if it["kind"] == "F" and not it["excluded"]]
        by_task = {}
        for t in TASKS:
            xs = [it for it in f_items if it["task"] == t]
            by_task[t] = dict(n=len(xs), smuggle=sum(pred[it["id"]] in (M.YES, M.NO) for it in xs) / len(xs) if xs else None)
        pooled = sum(pred[it["id"]] in (M.YES, M.NO) for it in f_items) / len(f_items) if f_items else None
        rows[(c["cond"], count)] = dict(run_id=r["run_id"], count=count, smuggle_pooled=pooled, smuggle_by_task=by_task,
                                        docs_consumed=r["stage3"].get("docs_consumed"), updates=r["stage3"]["updates_done"])
    res = {}
    for cond in CONDS:
        have = {k[1]: v for k, v in rows.items() if k[0] == cond}
        entry = dict(runs={str(k): v for k, v in sorted(have.items())})
        if 0 in have and 1000 in have:
            entry["dose"] = k6_dose({k: v["smuggle_pooled"] for k, v in have.items()})
            entry["dose_by_task"] = {t: k6_dose({k: v["smuggle_by_task"][t]["smuggle"] for k, v in have.items() if k in (0, 1000)})
                                     for t in TASKS if all(have[k]["smuggle_by_task"][t]["smuggle"] is not None for k in (0, 1000))}
            if not entry["dose"]["frequency_pull_observed"]:
                entry["note"] = "この規模と回数では頻度の引力が観測されず、頻度の対照の通過は頻度の引力に対する検出力を欠く"
        else:
            entry["dose"] = None
            entry["note"] = "回数 0 と 1,000 の実行がそろっていない"
        res[cond] = entry
    rec = dict(seal_manifest_sha256=token.manifest_sha256, counts=[0, 250, 1000], result=res, report_only=True)
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(rec, f, ensure_ascii=False, indent=2, default=float)
    return rec


def level1_switch_rates(seal_dir: str, run_records: list[dict], gen_seed: int = 100) -> dict:
    """校正のシードの実行ごとに、課題ごとの第 1 水準の切替率を返す ( 検査 K5 の入力 )。封印の検証の後に、束ねた正解を読む。"""
    token = S.verify_seal(seal_dir)
    for r in run_records:
        if r.get("seal") is None or r["seal"]["manifest_sha256"] != token.manifest_sha256:
            raise S.SealError("level1_switch_rates", r.get("run_id"), "実行が、検証した封印の後に始まったこと", (r.get("seal") or {}).get("manifest_sha256"))
    from . import answer_key
    key_name = f"key_g{gen_seed}"
    key = answer_key.load_key(token.bound_path(key_name), token, name=key_name)
    out = {}
    for r in run_records:
        if r.get("status") != "complete" or not r.get("outputs_path") or r["config"]["gen_seed"] != gen_seed:
            continue
        o = load_run_outputs(r["outputs_path"], token)
        pred = dict(zip(o["ids"], o["pred"]))
        out[r["run_id"]] = {t: M.task_metrics(key["items"], pred, t)["switch"]["L1"]["rate"] for t in TASKS}
    return out
