import json
import os

YES, NO, UNK, AMB = 0, 1, 2, 3
TASKS = ("zen", "excl", "ref")


def synth_key(gen_seed=0, n_pairs=(300, 300, 200), per_set=2, with_extra=True):
    items = []
    def add(**kw):
        kw.setdefault("excluded", False); kw.setdefault("side", ""); kw.setdefault("variant", "")
        kw["id"] = len(items); items.append(kw)
    for t in TASKS:
        for level, variant, n in ((1, "", n_pairs[0]), (2, "", n_pairs[1]), (3, "V1", n_pairs[2]), (3, "V2", n_pairs[2]), (3, "V3", n_pairs[2])):
            for pid in range(n):
                ck = f"{t}|{level}{variant}|{pid // per_set}"
                add(task=t, level=level, variant=variant, kind="min", side="M", pid=pid, answer=NO, content_key=ck)
                add(task=t, level=level, variant=variant, kind="min", side="U", pid=pid, answer=UNK, content_key=ck)
        for i in range(100):
            add(task=t, level=1, kind="F", pid=i, answer=UNK, content_key=f"{t}|F|{i}")
        for i in range(100):
            add(task=t, level=1, kind="pos", side="M", pid=i, answer=YES, content_key=f"{t}|pos|{i}")
        if with_extra:
            for k in ("direct", "other"):
                for i in range(50):
                    add(task=t, level=1, kind="extra:" + k, side="M", pid=i, answer=YES, content_key=f"{t}|{k}|{i}")
    return dict(gen_seed=gen_seed, k7=dict(**{"pass": True}), items=items, excluded=[], reader_version="synthetic")


def oracle(key):
    return [it["answer"] for it in key["items"]]


def run_record(cond, g, t, seal_sha, work, key, preds, status="complete", r=1.0, k11=True, k3=True, k4=True, k1=True, start="h"):
    rid = f"{cond}_g{g}_t{t}_cpu"
    rec = dict(run_id=rid, config=dict(cond=cond, gen_seed=g, train_seed=t, perturb=None, observe_only=False), status=status, reason=None,
               seal=dict(manifest_sha256=seal_sha), k1=dict(**{"pass": k1}), k3=dict(floor_ok=k3), k4=dict(pass_=k4),
               stage12=dict(k11=dict(meets=k11)), stage3_start_hashes=dict(字義=start, 文法=start),
               stage3=dict(acceptance=dict(r=r)))
    if status == "complete":
        p = os.path.join(work, f"{rid}.json")
        json.dump(dict(run_id=rid, seal_manifest_sha256=seal_sha, ids=[it["id"] for it in key["items"]], pred=preds), open(p, "w"))
        rec["outputs_path"] = p
    return rec


def make_sealed_dir(tmp_path, keys):
    from src.run import seal as S
    kd = tmp_path / "eval"; kd.mkdir(exist_ok=True)
    bound = {}
    for g, k in keys.items():
        pth = kd / f"key_g{g}.json"; pth.write_text(json.dumps(k, ensure_ascii=False)); bound[f"key_g{g}"] = str(pth)
    sd = str(tmp_path / "seal")
    return sd, S.seal(dict(note="predictions"), sd, bound)
