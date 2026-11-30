from __future__ import annotations

import json
import sys

import numpy as np
from scipy.optimize import linprog, minimize


def configs(n: int):
    cfg = []
    for y in range(1, n):
        for x in range(0, y):
            cfg.append((x, y, "X", x))
            for p in range(1, n):
                if p not in (x, y):
                    cfg.append((x, y, "D", p))
    return cfg


def constraint_rows(n: int, cfg):
    A = [[(1.0 if c[1] == i else 0.0) - (1.0 if c[3] == i else 0.0) for c in cfg] for i in range(n)]
    A.append([1.0 if c[2] == "X" else 0.0 for c in cfg])
    b = [0.0] * n + [0.5]
    return np.array(A), np.array(b)


def solve(n: int):
    cfg = configs(n)
    A, b = constraint_rows(n, cfg)
    m = len(cfg)
    if n <= 3:
        Aeq = np.vstack([A, np.ones(m)])
        beq = np.append(b, 1.0)
        w = linprog([0] * m, A_eq=Aeq, b_eq=beq, bounds=(0, None), method="highs").x
    else:
        def dual(lam):
            z = lam @ A
            zmax = z.max()
            e = np.exp(z - zmax)
            Z = e.sum()
            return np.log(Z) + zmax - lam @ b, A @ (e / Z) - b
        r = minimize(lambda l: dual(l)[0], np.zeros(A.shape[0]), jac=lambda l: dual(l)[1], method="L-BFGS-B",
                     options=dict(maxiter=2000, ftol=1e-15, gtol=1e-10))
        z = r.x @ A
        e = np.exp(z - z.max())
        w = e / e.sum()
    Aeq = np.vstack([A, np.ones(m)])
    beq = np.append(b, 1.0)
    err = float(np.abs(Aeq @ w - beq).max())
    return [(c, float(wi)) for c, wi in zip(cfg, w)], err


def residuals(n: int, table) -> dict:
    cfg = [tuple(c) for c, _ in table]
    w = np.array([x for _, x in table])
    A, b = constraint_rows(n, cfg)
    return dict(marginal_and_rho=float(np.abs(A @ w - b).max()), total=float(abs(w.sum() - 1.0)))


if __name__ == "__main__":
    out = {}
    for n in [int(a) for a in sys.argv[2:]] or [6, 7, 8, 9, 10, 11, 12, 13]:
        t, err = solve(n)
        assert err < 1e-6, (n, err)
        out[str(n)] = t
    json.dump(out, open(sys.argv[1], "w"))
