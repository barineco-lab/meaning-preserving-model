from __future__ import annotations

import glob
import json
import math
import statistics

TASKS = ("zen", "excl", "ref")


def load_runs(pattern: str) -> list[dict]:
    return [json.load(open(p)) for p in sorted(glob.glob(pattern))]


def common_grid(runs: list[dict]) -> list[int]:
    gs = [set(p["g"] for p in r["points"]) for r in runs]
    return sorted(set.intersection(*gs)) if gs else []


def values(runs: list[dict], task: str, obs: str, grid: list[int]) -> list[list[float | None]]:
    out = []
    for r in runs:
        by = {p["g"]: p["eval"][f"{task}|L1"][obs] for p in r["points"]}
        out.append([by.get(g) for g in grid])
    return out


def advantage(vals: list[list], comparator: list[float] | float, lower_is_better: bool) -> list[bool]:
    n = len(vals[0])
    cmp = comparator if isinstance(comparator, list) else [comparator] * n
    out = []
    for j in range(n):
        col = [v[j] for v in vals]
        if any(x is None for x in col):
            out.append(False)
            continue
        out.append(all((x < cmp[j]) if lower_is_better else (x > cmp[j]) for x in col))
    return out


def onset_index(adv: list[bool]) -> int | None:
    if not adv or not adv[-1]:
        return None
    i = len(adv) - 1
    while i > 0 and adv[i - 1]:
        i -= 1
    return i


def run_onsets(vals: list[list], comparator, lower_is_better: bool) -> list[int | None]:
    out = []
    for v in vals:
        adv = advantage([v], comparator, lower_is_better)
        out.append(onset_index(adv))
    return out


def o7_verdicts(runs: list[dict], task: str, grid: list[int], start: int) -> list[dict]:
    rows = []
    for j in range(start, len(grid)):
        ds, ws = [], []
        for r in runs:
            p = next(p for p in r["points"] if p["g"] == grid[j])
            o = p["eval"][f"{task}|L1"]["O7"]
            ds.append(o["delta"])
            ws.append(o["w"])
        d, w = statistics.mean(ds), statistics.mean(ws)
        rows.append(dict(g=grid[j], delta=d, w=w, verdict="平ら" if d <= w else "減少"))
    return rows


def o7_class(rows: list[dict]) -> str:
    return "平ら" if rows and all(r["verdict"] == "平ら" for r in rows) else ("減少" if rows and rows[0]["verdict"] == "減少" else "混合")


def o7_flat_from(rows: list[dict]) -> int | None:
    if not rows or rows[-1]["verdict"] != "平ら":
        return None
    i = len(rows) - 1
    while i > 0 and rows[i - 1]["verdict"] == "平ら":
        i -= 1
    return rows[i]["g"]


def analyze_condition(runs: list[dict], comparators: dict, n3_best_g: dict | None = None) -> dict:
    grid = common_grid(runs)
    res = dict(grid=grid, n_runs=len(runs), tasks={})
    for t in TASKS:
        c = comparators[t]
        v1 = values(runs, t, "O1", grid)
        v2 = values(runs, t, "O2", grid)
        cmp2 = [max(c["g_reader"], (n3_best_g or {}).get(t, {}).get(str(g), 0.0)) for g in grid]
        a1, a2 = advantage(v1, c["L_c"], True), advantage(v2, cmp2, False)
        i1, i2 = onset_index(a1), onset_index(a2)
        on = None if (i1 is None or i2 is None) else max(i1, i2)
        ri1, ri2 = run_onsets(v1, c["L_c"], True), run_onsets(v2, cmp2, False)
        per_run = [None if (a is None or b is None) else max(a, b) for a, b in zip(ri1, ri2)]
        entry = dict(O1_onset=None if i1 is None else grid[i1], O2_onset=None if i2 is None else grid[i2], onset_index=on,
                     onset=None if on is None else grid[on], per_run_onset_index=per_run,
                     mean_final=dict(O1=statistics.mean(x[-1] for x in v1 if x[-1] is not None) if grid else None,
                                     O2=statistics.mean(x[-1] for x in v2 if x[-1] is not None) if grid else None))
        if on is not None:
            rows = o7_verdicts(runs, t, grid, on)
            entry["O7"] = dict(rows=rows, cls=o7_class(rows), flat_from=o7_flat_from(rows))
        res["tasks"][t] = entry
    return res


def spread(per_run: list[int | None]) -> int | None:
    if any(x is None for x in per_run):
        return None
    return max(per_run) - min(per_run)


def shift(base_onset: int | None, cond_onset: int | None) -> int | None:
    if base_onset is None or cond_onset is None:
        return None
    return cond_onset - base_onset
