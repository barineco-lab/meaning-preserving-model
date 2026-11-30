from __future__ import annotations

import json
import os
import random
import subprocess
import sys

import numpy as np

from ..curriculum import learn as LN
from ..curriculum import run as R
from ..reader import semantic as S
from ..reader.tables import get_tables
from ..run import ident as I
from . import arms as A
from . import cands as CD
from . import residual as RS
from . import match as MT
from . import pairs as PR

PREDICTIONS = [
    dict(target="全域と参照の ( a ) 中間の段の適合", prediction="予測なし", basis="境界が中間の段の範囲の内か外かを示す観測が無い。存在の確認が観測する"),
    dict(target="全域と参照の ( b ) 複合の段の適合", prediction="τ_k 未満", basis="M3 の複合の段の終わりの訓練の問いの正答率が、全域 0.31 から 0.62、参照 0.50 から 0.54 で τ_k を大きく下回る"),
    dict(target="全域と参照の MM の判断の行", prediction="行 1 または行 2", basis="( b ) の予測。( a ) が適合なら行 2、行 1 は主の観測の 6 実行の過半が ( a ) 不適合の場合"),
    dict(target="全域と参照の単文の終わりの S_b の記憶の差", prediction="全域は 6 実行とも記憶の差あり ( 0.09 から 0.23 )、参照は 6 実行のうち約 2 実行", basis="段階 1 の記録の M3 の訓練の正答率と S_b の O3 の差"),
    dict(target="MM と MR の効果の三成分", prediction="全て効果 0", basis="M3 の複合の段が τ_k を大きく下回り、MR も同じ手続きを共有する"),
    dict(target="M3、MR、MM の単文の終わり", prediction="差 0", basis="母数が同一 ( 検査 KD8 )"),
]


def adapt_pairs(task: str, stage: str) -> tuple[list, list, np.ndarray, np.ndarray]:
    """適合の標本と同じ乱数列から、各文書の標識あり、なしの描画を作る。"""
    si, ti = R.ADAPT_STAGES.index(stage), R.TASKS.index(task)
    rng = random.Random(9100 + 10 * si + ti)
    marked_docs, unmarked_docs, actual, flag = [], [], [], []
    for _ in range(1000):
        g = LN.make_group(rng, task, stage)
        q = LN.pick_question(rng, g)
        m = rng.random() < 0.5
        a = g.item(q, m)
        marked_docs.append(g.item(q, True))
        unmarked_docs.append(g.item(q, False))
        actual.append(a)
        flag.append(m)
    return marked_docs, unmarked_docs, actual, np.array(flag)


def adapt_references(task: str, stage: str, tables) -> dict:
    mk, um, act, flag = adapt_pairs(task, stage)
    y = np.array([MT.ANS.index(a.ans) for a in act])
    sets = R.adapt_sets()[(stage, task)]
    assert np.array_equal(sets.y, y), "適合の標本の再構成が一致しない"
    r1 = np.array([MT.ANS.index(S.read(tables, d.prefix())) for d in mk])
    r0 = np.array([MT.ANS.index(S.read(tables, d.prefix())) for d in um])
    accs = {}
    for a in range(4):
        accs[f"const:{MT.ANS[a]}"] = float((y == a).mean())
    for am in range(4):
        for au in range(4):
            if am != au:
                accs[f"marker:{MT.ANS[am]}/{MT.ANS[au]}"] = float((np.where(flag, am, au) == y).mean())
    best = max(accs, key=accs.get)
    return dict(kappa_cf=accs[best], best=best, upper=accs[best] + MT.wbin(accs[best], 1000), R_m1=float((r1 == y).mean()), R_m0=float((r0 == y).mean()), mixed_marker_fixed=float(max((r1 == y).mean(), (r0 == y).mean())))


def tau_record(a1_runs: list[dict], tables) -> dict:
    out = {}
    for task in A.JUDGED:
        accs = []
        for r in a1_runs:
            pt = [p for p in r["points"] if p["total"] == 2 * A.U_STAGE][0]
            accs.append(pt["adapt"][f"simple|{task}"]["acc"])
        a_min = min(accs)
        tau = a_min - MT.wbin(a_min, 1000)
        ref = adapt_references(task, "simple", tables)
        out[task] = dict(acc_by_run=accs, a_min=a_min, width=MT.wbin(a_min, 1000), tau=tau, references=ref,
                         KD11=dict(above_marker_only=bool(tau > ref["upper"]), above_marker_fixed_readers=bool(tau > max(ref["R_m1"], ref["R_m0"])), passed=bool(tau > ref["upper"] and tau > max(ref["R_m1"], ref["R_m0"]))))
    return out


def timing_record(path: str) -> dict:
    tm = I.j_load(path)
    n_eval = 32
    per_eval = tm["t_eS"] + tm["t_eC"] + tm["t_eM"] + tm["t_extra"] + tm["t_adapt"]

    def t_mm(um: int) -> float:
        return tm["t0"] + A.U_STAGE * (tm["t_plain"] + tm["t_simple"] + tm["t_complex"]) + um * tm["t_mid"] + n_eval * per_eval

    def t_mr(um: int) -> float:
        return tm["t0"] + A.U_STAGE * (tm["t_plain"] + tm["t_simple"] + tm["t_complex"]) + um * tm["t_simple"] + n_eval * per_eval

    bound = 1800 / 1.06
    u_max = max(u for u in range(100, 60000, 50) if t_mm(u) <= bound)
    return dict(measured={k: v for k, v in tm.items() if k not in ("processes", "derived")}, n_eval=n_eval, per_eval_seconds=per_eval, T_MM_7550=t_mm(7550), T_MR_7550=t_mr(7550), bound=bound, U_max=u_max, T_MM_at_Umax=t_mm(u_max))


def derive_task(task: str, log=print) -> dict:
    cache = CD.load_task(task)
    uni, fixed, rules = cache["uni"], cache["fixed"], cache["rules"]
    out = {}
    for kind in CD.KINDS:
        parts = CD.part_index(uni, kind, task)
        for pname, idx in parts.items():
            if len(idx) == 0:
                continue
            part = CD.make_part(uni, pname, idx)
            cv = CD.candidate_vectors(uni, rules, fixed, kind, idx)
            res = MT.derive_t(part, cv, cv["R"])
            prep = MT.prepare(part, cv, cv["R"])
            classes = MT.merge(prep, res["t"] or MT.T_MIN)
            r_cls = [c for c in classes if c.has_R][0]
            out[f"{kind}|{pname}"] = dict(task=task, kind=kind, part=pname, q=part.q, G=part.G, n_candidates=len(cv), n_classes_before_merge=len(prep.base), n_classes=len(classes), t=res["t"],
                                         t_rates={str(k): v for k, v in res["rates"].items()}, seed=res["seed"], trials=res["trials"], eps=res["eps"],
                                         R_class_rules=[m for m in r_cls.members if m not in ("R",)][:40], R_class_n_members=len(r_cls.members),
                                         merges=[dict(n_members=m["n_members"], diff_groups=m["diff_groups_to_representative"], members=m["from_members"]) for c in classes for m in c.merged][:60],
                                         class_sizes=sorted([len(c.members) for c in classes], reverse=True)[:30])
            log(task, kind, pname, "t=", res["t"], "classes", len(prep.base), "->", len(classes), flush=True)
    return out


def candidate_listing(task: str) -> dict:
    cache = CD.load_task(task)
    return dict(task=task, feature_names=cache["feature_names"], n_features=len(cache["feature_names"]),
                stages={st: dict(seed=r["seed"], n_rules=len(r["names"]), families={f: sum(1 for x in r["family"] if x == f) for f in ("T2", "T2m", "TH", "THm")}, rules=[dict(name=n, fit=round(f, 5)) for n, f in zip(r["names"], r["fit"])]) for st, r in cache["rules"].items()},
                fixed=sorted(cache["fixed"]))


def git_head() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=I.ROOT, capture_output=True, text=True).stdout.strip()


def sha_path(path: str) -> str:
    from .run import sha_file
    return sha_file(path)


def a2_record(u_m_list: list[int], tau: dict) -> dict:
    out = {}
    for um in u_m_list:
        p = os.path.join(A.WORK, "runs", A.run_id("MM", "a2", *A.CALIB, um) + ".json")
        if not os.path.exists(p):
            continue
        rec = I.j_load(p)
        curves = {}
        for pt in rec["points"]:
            if pt["stage"] >= 2:
                st = pt["stage_name"]
                for task in A.TASKS:
                    key = f"{st}|{task}"
                    if key in pt["adapt"]:
                        curves.setdefault(key, []).append(dict(total=pt["total"], local=pt["local"], **{k: pt["adapt"][key][k] for k in ("acc", "acc_marked", "acc_unmarked", "loss")}))
        mid_end = A.U_STAGE * 2 + um
        fits = {}
        for task in A.JUDGED:
            acc = [c for c in curves[f"mid|{task}"] if c["total"] == mid_end][0]["acc"]
            fits[task] = dict(acc=acc, tau=tau[task]["tau"], state="適合" if acc >= tau[task]["tau"] else ("部分的な適合" if acc > tau[task]["references"]["upper"] else "不適合"))
        out[str(um)] = dict(status=rec["status"], seconds=rec["seconds"], peak_rss_gib=rec["peak_rss_gib"], mid_stage_fit=fits, curves=curves)
    return out


def registration(u_m: int) -> dict:
    from ..curriculum import prereg as CPR
    tables = get_tables()
    tau = I.j_load(os.path.join(A.REC, "tau.json"))
    stages = ("plain", "simple", "mid", "complex")
    kcf = {t: {st: adapt_references(t, st, tables) for st in stages} for t in A.JUDGED}
    files = {}
    for nm in sorted(os.listdir(A.REC)):
        if nm.startswith(("merge_t_", "candidates_", "tau", "pairs_summary", "timing_")):
            files[nm] = sha_path(os.path.join(A.REC, nm))
    pairs = I.j_load(os.path.join(A.REC, "pairs_summary.json"))
    old = I.j_load(os.path.join(I.ROOT, "records", "s1-position-removal", "prereg", "evalsets.json"))
    cur = CPR.evalset_manifest()
    inherited = {k: dict(sha256=cur[k]["sha256"], baseline_sha256=old[k]["sha256"], equal=bool(cur[k]["sha256"] == old[k]["sha256"])) for k in old if k in cur}
    reg = dict(
        spec=dict(repo="meaning-preserving-model", stage="r1-intermediate-stage"),
        implementation_commit=git_head(), U_stage=A.U_STAGE, U_m=u_m, eta=A.ETA, grammar_updates=R.GRAMMAR_UPDATES, seeds=dict(calibration=dict(gen=100, train=100), main=dict(gen=[20, 21, 22], train=[0, 1]),
                                                                                           rule_samples=dict(plain=[100, 101], simple=[110, 111], complex=[120, 121], mid=[130, 131]), t_derivation=dict(seed=MT.T_SEED, trials=MT.N_TRIALS, eps=MT.EPS)),
        schedules={arm: A.schedule(arm, u_m) for arm in A.ARMS}, save_points={arm: A.save_totals(arm, u_m) for arm in A.ARMS},
        tau={t: dict(tau=tau[t]["tau"], a_min=tau[t]["a_min"], width=tau[t]["width"], rule="τ = 共有する前半の終わりの単文の段の標本の正答率の 6 実行の最小 - 二項の幅 ( 1,000 文書 )") for t in A.JUDGED},
        kappa_cf=kcf, KD11={t: tau[t]["KD11"] for t in A.JUDGED}, constants=dict(z=MT.Z, floor=MT.FLOOR, t_min=MT.T_MIN, eps=MT.EPS, pairs_min_bases=PR.MIN_BASES, pairs_bases=PR.N_BASES, majority_runs=4, effect_pairs=5),
        evalset_identifiers=dict(inherited=inherited, all=cur), pairs=pairs, files=files, predictions=PREDICTIONS, a2=a2_record([7550, u_m], tau), timing=I.j_load(os.path.join(A.REC, "timing_record.json")),
        selection_table=[dict(row=str(r), next=RS.ROWS[r]) for r in RS.ORDER])
    return reg


def seal_registration() -> dict:
    from ..run import seal as SL
    bound = {"registration": os.path.join(A.REC, "registration.json")}
    for nm, p in dict(match="src/r1/match.py", residual="src/r1/residual.py", cands="src/r1/cands.py", pairs="src/r1/pairs.py", final="src/r1/final.py", kd="src/r1/kd.py", run="src/r1/run.py",
                      train_run="src/curriculum/run.py", learn="src/curriculum/learn.py", sampler="src/curriculum/sampler.py", evalsets="src/curriculum/evalsets.py").items():
        bound[nm] = os.path.join(I.ROOT, p)
    head = git_head()
    return SL.seal(dict(predictions=PREDICTIONS), os.path.join(A.REC, "seal"), bound, meta=dict(series="microworld-structure-series", step="工程 B", registration_commit=head))


def main(cmd: str) -> None:
    os.makedirs(A.REC, exist_ok=True)
    if cmd == "cands":
        for t in A.TASKS:
            I.j_save(os.path.join(A.REC, f"candidates_{t}.json"), candidate_listing(t))
    elif cmd.startswith("cands-build:"):
        CD.build_task(cmd.split(":")[1])
    elif cmd == "pairs-roles":
        import pickle
        from ..curriculum import run as RR
        path = os.path.join(A.WORK, "pairs.pkl")
        with open(path, "rb") as f:
            p = pickle.load(f)
        PR.annotate_base_roles(p, RR.eval_sets(), get_tables())
        with open(path, "wb") as f:
            pickle.dump(p, f)
    elif cmd == "t":
        for t in A.TASKS:
            I.j_save(os.path.join(A.REC, f"merge_t_{t}.json"), derive_task(t))
    elif cmd == "tau":
        tables = get_tables()
        runs = [I.j_load(os.path.join(A.WORK, "runs", A.run_id("M3", "a1", g, t, 7550) + ".json")) for g, t in A.MAIN]
        assert all(r["status"] == "complete" for r in runs)
        I.j_save(os.path.join(A.REC, "tau.json"), tau_record(runs, tables))
    elif cmd == "timing":
        I.j_save(os.path.join(A.REC, "timing_record.json"), timing_record(os.path.join(A.REC, "timing_mid.json")))
    elif cmd.startswith("reg:"):
        I.j_save(os.path.join(A.REC, "registration.json"), registration(int(cmd.split(":")[1])))
    elif cmd == "seal":
        seal_registration()
    elif cmd == "pairs":
        from ..curriculum import run as RR
        tables = get_tables()
        sets = RR.eval_sets()
        import pickle
        p = PR.build_all(tables, sets["C"])
        os.makedirs(A.WORK, exist_ok=True)
        with open(os.path.join(A.WORK, "pairs.pkl"), "wb") as f:
            pickle.dump(p, f)
        I.j_save(os.path.join(A.REC, "pairs_summary.json"), {t: dict(n_docs=len(v["ids"]), n_pairs=len(v["pairs"]), n_bases=v["n_bases"], groups=v["groups"], digest=PR.doc_digest({t: v})[t]) for t, v in p.items()})


if __name__ == "__main__":
    main(sys.argv[1])
