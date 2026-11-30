from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .layers import xavier_normal_

EPS = 1e-6
LOG_CAP = 1.0 - 1e-6


@dataclass(frozen=True)
class GateInit:
    name: str
    b_w: float
    b_e: float
    b_new: float = 4.0


CANDIDATES = [
    GateInit("C0", -2.0, -1.0), GateInit("C1", -1.0, -1.0), GateInit("C2", -3.0, 0.0),
    GateInit("C3", -2.0, 0.0), GateInit("C4", -1.0, 0.0), GateInit("C5", 0.0, 0.0),
]

ATTN_SCALE = 1.0 / 16.0
NORM_EPS = 1e-5


def normalize_input(h: torch.Tensor) -> torch.Tensor:
    mu = h.mean(-1, keepdim=True)
    var = ((h - mu) ** 2).mean(-1, keepdim=True)
    return (h - mu) / torch.sqrt(var + NORM_EPS)


def aggregate(x: torch.Tensor, mask: torch.Tensor | None, dims: tuple[int, ...]) -> torch.Tensor:
    if mask is not None:
        x = x * mask
    s = torch.log1p(-x.clamp(max=LOG_CAP)).sum(dim=dims)
    return 1.0 - torch.exp(s)


def rel_bias(rho: torch.Tensor, T: int) -> torch.Tensor:
    idx = torch.arange(T, device=rho.device)
    d = (idx[:, None] - idx[None, :]).clamp(0, rho.shape[0] - 1)
    return rho[d]


class Judgment(nn.Module):
    def __init__(self, d_h: int = 48, d_k: int = 16, max_len: int = 64, gate: GateInit = CANDIDATES[0], normalize: bool = True):
        super().__init__()
        self.d_h, self.d_k, self.max_len, self.gate, self.normalize = d_h, d_k, max_len, gate, normalize
        lin = lambda i, o: nn.Linear(i, o)
        self.Wqp, self.Wkp = lin(d_h, d_k), lin(d_h, d_k)
        self.rho_p = nn.Parameter(torch.zeros(max_len))
        self.wn = lin(d_h, 1)
        self.ww = lin(d_h, 1)
        self.Wv = lin(d_h, 3)
        self.Wqs, self.Wks = lin(d_h, d_k), lin(d_h, d_k)
        self.rho_s = nn.Parameter(torch.zeros(max_len))
        self.Wqc, self.Wkc = lin(d_h, d_k), lin(d_h, d_k)
        self.rho_c = nn.Parameter(torch.zeros(max_len))
        self.Wqq, self.Wkq = lin(d_h, d_k), lin(d_h, d_k)
        self.rho_q = nn.Parameter(torch.zeros(max_len))
        self.Wqd, self.Wkd = lin(d_h, d_k), lin(d_h, d_k)
        self.rho_d = nn.Parameter(torch.zeros(max_len))
        self.we = lin(d_h, 1)
        self.Wqm, self.Wkm = lin(d_h, d_k), lin(d_h, d_k)
        self.rho_m = nn.Parameter(torch.zeros(max_len))
        self.bm = nn.Parameter(torch.zeros(1))
        self.Wout = lin(4, d_h)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        g = self.gate
        for m in self.modules():
            if isinstance(m, nn.Linear):
                xavier_normal_(m)
        with torch.no_grad():
            for rho in (self.rho_p, self.rho_s, self.rho_c, self.rho_q, self.rho_d, self.rho_m):
                rho.zero_()
            self.wn.bias.fill_(g.b_new)
            self.ww.bias.fill_(g.b_w)
            self.we.bias.fill_(g.b_e)
            self.bm.fill_(g.b_e)

    GROUPS = {
        "点": ["Wqp", "Wkp", "rho_p", "wn"],
        "記録": ["ww", "Wv", "Wqs", "Wks", "rho_s", "Wqc", "Wkc", "rho_c"],
        "問い": ["Wqq", "Wkq", "rho_q", "Wqd", "Wkd", "rho_d"],
        "群": ["we", "Wqm", "Wkm", "rho_m", "bm"],
        "出力": ["Wout"],
    }

    def group_params(self, name: str) -> list[nn.Parameter]:
        out: list[nn.Parameter] = []
        for a in self.GROUPS[name]:
            mod = getattr(self, a)
            out += [mod] if isinstance(mod, nn.Parameter) else list(mod.parameters())
        return out


    @staticmethod
    def omega_forward(lam_new: torch.Tensor, lam: torch.Tensor, override=None) -> torch.Tensor:
        B, T = lam_new.shape
        eye = torch.eye(T, device=lam.device, dtype=lam.dtype)
        rows: list[torch.Tensor] = []
        for t in range(T):
            r = lam_new[:, t, None] * eye[t][None, :]
            if t > 0:
                prev = torch.stack(rows, dim=1)
                r = r + torch.einsum("bs,bsu->bu", lam[:, t, :t], prev)
            if override is not None:
                om_star, dmask = override
                r = torch.where(dmask[:, t, None], om_star[:, t], r)
            rows.append(r)
        return torch.stack(rows, dim=1)

    @staticmethod
    def omega_solve(lam_new: torch.Tensor, lam: torch.Tensor, override=None) -> torch.Tensor:
        B, T = lam_new.shape
        eye = torch.eye(T, device=lam.device, dtype=lam.dtype)
        Pi = lam
        rhs = lam_new[:, :, None] * eye[None]
        if override is not None:
            om_star, dmask = override
            Pi = Pi * (~dmask)[:, :, None]
            rhs = torch.where(dmask[:, :, None], om_star, rhs)
        A = eye[None] - Pi
        return torch.linalg.solve_triangular(A, rhs, upper=False)


    fast = False
    block = 8

    def forward(self, h: torch.Tensor, lengths: torch.Tensor, override=None, solver: str = "forward",
                return_aux: bool = False):
        if self.fast and override is None and not return_aux:
            return self.forward_fast(h)
        Bsz, T, _ = h.shape
        dev = h.device
        h = normalize_input(h) if self.normalize else h
        idx = torch.arange(T, device=dev)
        strict = (idx[:, None] > idx[None, :])
        incl = (idx[:, None] >= idx[None, :])
        pub_star, dmask = (override if override is not None else (None, None))

        def ov(name: str, own: torch.Tensor) -> torch.Tensor:
            if pub_star is None:
                return own
            m = dmask.view(Bsz, T, *([1] * (own.dim() - 2)))
            return torch.where(m, pub_star[name], own)

        qp = self.Wqp(h); kp = ov("kp", self.Wkp(h))
        qs = self.Wqs(h); ks = ov("ks", self.Wks(h))
        qc = self.Wqc(h); kc = ov("kc", self.Wkc(h))
        qq = self.Wqq(h); kq = ov("kq", self.Wkq(h))
        qd = self.Wqd(h); kd = ov("kd", self.Wkd(h))
        qm = self.Wqm(h); km = ov("km", self.Wkm(h))
        w = ov("w", torch.sigmoid(self.ww(h)).squeeze(-1))
        v = ov("v", torch.softmax(self.Wv(h), dim=-1))
        eta = ov("eta", torch.sigmoid(self.we(h)).squeeze(-1))

        bias_p = rel_bias(self.rho_p, T).to(dev)
        lp = torch.einsum("btk,bsk->bts", qp, kp) * ATTN_SCALE + bias_p
        lp = lp.masked_fill(~strict[None], float("-inf"))
        lnew = self.wn(h).squeeze(-1)
        lamall = torch.softmax(torch.cat([lnew[:, :, None], lp], dim=-1), dim=-1)
        lam_new, lam = lamall[..., 0], lamall[..., 1:]
        ovr = (pub_star["Omega"], dmask) if pub_star is not None else None
        Om = self.omega_forward(lam_new, lam, ovr) if solver == "forward" else self.omega_solve(lam_new, lam, ovr)

        def attend(qx, kx, rho):
            lg = torch.einsum("btk,bsk->bts", qx, kx) * ATTN_SCALE + rel_bias(rho, T).to(dev)
            return torch.softmax(lg.masked_fill(~incl[None], float("-inf")), dim=-1)

        sigma = ov("sigma", attend(qs, ks, self.rho_s) @ Om)
        tau = ov("tau", attend(qc, kc, self.rho_c) @ Om)
        pi = attend(qq, kq, self.rho_q) @ Om
        theta = attend(qd, kd, self.rho_d) @ Om
        mlog = torch.einsum("btk,bsk->bts", qm, km) * ATTN_SCALE + rel_bias(self.rho_m, T).to(dev) + self.bm
        m = ov("m", torch.sigmoid(mlog) * incl[None])

        q = torch.einsum("bts,bis->bti", pi, sigma)
        cc = torch.einsum("bts,bis->bti", theta, tau)
        wpos, wneg = w * v[..., 0], w * v[..., 1]
        mask_ti = strict[None].to(h.dtype)
        qc_ti = q * cc
        y1 = aggregate(qc_ti * wpos[:, None, :], mask_ti, (2,))
        n1 = aggregate(qc_ti * wneg[:, None, :], mask_ti, (2,))

        dis = torch.einsum("bik,bsk->bis", tau, Om)
        base = q[:, :, None, :] * dis.transpose(1, 2)[:, None, :, :]
        mask_tsi = strict[None, :, None, :].to(h.dtype)
        Yev = aggregate(base * wpos[:, None, None, :], mask_tsi, (3,))
        Nev = aggregate(base * wneg[:, None, None, :], mask_tsi, (3,))

        mk = m[:, None, :, :]
        L = torch.log1p(-(mk * Yev[:, :, None, :]).clamp(max=LOG_CAP)) * incl[None, None].to(h.dtype)
        Ssum = L.sum(-1)
        alpha = (1.0 - Nev)[:, :, None, :] * torch.exp(Ssum[..., None] - L)
        mA = mk * alpha
        sum_mA = mA.sum(-1)
        phi = mA / (sum_mA[..., None] + EPS)
        sum_m_other = m.sum(-1)[:, None, :, None] - mk
        zeta = 1.0 - (sum_mA[..., None] - mA) / (sum_m_other + EPS)
        yes = phi * zeta
        no = 1.0 - alpha
        th_s = torch.einsum("btk,bsk->bts", theta, Om)
        mu = mk * th_s[:, :, None, :]
        tk = incl[None, :, :, None].to(h.dtype)
        ks_mask = incl[None, None, :, :].to(h.dtype)
        gate_k = eta[:, None, :, None] * mu * tk * ks_mask
        ones = torch.ones_like(gate_k)
        yG = aggregate(gate_k * yes, ones, (2, 3))
        nG = aggregate(gate_k * no, ones, (2, 3))

        ys = 1.0 - (1.0 - y1) * (1.0 - yG)
        ns = 1.0 - (1.0 - n1) * (1.0 - nG)
        nus = (1.0 - ys) * (1.0 - ns)
        tot = ys + ns + nus
        ys_, ns_, nus_ = ys / tot, ns / tot, nus / tot
        split = 4.0 * q * (1.0 - q) * cc * (w * (v[..., 0] + v[..., 1]))[:, None, :]
        amb = aggregate(split, mask_ti, (2,))
        f = torch.stack([ys_, ns_, nus_, amb], dim=-1)
        j = self.Wout(f)

        public = dict(kp=kp, ks=ks, kc=kc, kq=kq, kd=kd, km=km, w=w, v=v, eta=eta, Omega=Om, sigma=sigma, tau=tau, m=m)
        if not return_aux:
            return j, public
        aux = dict(f=f, y1=y1, n1=n1, yG=yG, nG=nG, ys=ys, ns=ns, Omega=Om, q=q, c=cc, amb=amb, Y=Yev, N=Nev)
        return j, public, aux


    def forward_fast(self, h: torch.Tensor):
        Bsz, T, _ = h.shape
        dev = h.device
        h = normalize_input(h) if self.normalize else h
        idx = torch.arange(T, device=dev)
        strict = (idx[:, None] > idx[None, :])
        incl = (idx[:, None] >= idx[None, :])
        qp, kp = self.Wqp(h), self.Wkp(h)
        qs, ks = self.Wqs(h), self.Wks(h)
        qc, kc = self.Wqc(h), self.Wkc(h)
        qq, kq = self.Wqq(h), self.Wkq(h)
        qd, kd = self.Wqd(h), self.Wkd(h)
        qm, km = self.Wqm(h), self.Wkm(h)
        w = torch.sigmoid(self.ww(h)).squeeze(-1)
        v = torch.softmax(self.Wv(h), dim=-1)
        eta = torch.sigmoid(self.we(h)).squeeze(-1)
        lp = torch.einsum("btk,bsk->bts", qp, kp) * ATTN_SCALE + rel_bias(self.rho_p, T).to(dev)
        lp = lp.masked_fill(~strict[None], float("-inf"))
        lnew = self.wn(h).squeeze(-1)
        lamall = torch.softmax(torch.cat([lnew[:, :, None], lp], dim=-1), dim=-1)
        lam_new, lam = lamall[..., 0], lamall[..., 1:]
        Om = self.omega_forward(lam_new, lam, None)

        def attend(qx, kx, rho):
            lg = torch.einsum("btk,bsk->bts", qx, kx) * ATTN_SCALE + rel_bias(rho, T).to(dev)
            return torch.softmax(lg.masked_fill(~incl[None], float("-inf")), dim=-1)

        sigma = attend(qs, ks, self.rho_s) @ Om
        tau = attend(qc, kc, self.rho_c) @ Om
        pi = attend(qq, kq, self.rho_q) @ Om
        theta = attend(qd, kd, self.rho_d) @ Om
        mlog = torch.einsum("btk,bsk->bts", qm, km) * ATTN_SCALE + rel_bias(self.rho_m, T).to(dev) + self.bm
        m = torch.sigmoid(mlog) * incl[None]
        q = torch.einsum("bts,bis->bti", pi, sigma)
        cc = torch.einsum("bts,bis->bti", theta, tau)
        wpos, wneg = w * v[..., 0], w * v[..., 1]
        mask_ti = strict[None].to(h.dtype)
        qc_ti = q * cc
        y1 = aggregate(qc_ti * wpos[:, None, :], mask_ti, (2,))
        n1 = aggregate(qc_ti * wneg[:, None, :], mask_ti, (2,))
        dis = torch.einsum("bik,bsk->bis", tau, Om)
        th_s = torch.einsum("btk,bsk->bts", theta, Om)
        m_rowsum = m.sum(-1)
        yG_rows = []
        for a in range(0, T, self.block):
            e = min(a + self.block, T)
            sb = strict[a:e, :e].to(h.dtype)[None, :, None, :]
            base = q[:, a:e, None, :e] * dis[:, :e, :e].transpose(1, 2)[:, None]
            Yt = aggregate(base * wpos[:, None, None, :e], sb, (3,))
            Nt = aggregate(base * wneg[:, None, None, :e], sb, (3,))
            mt = m[:, None, :e, :e]
            inc = incl[:e, :e][None, None].to(h.dtype)
            Lt = torch.log1p(-(mt * Yt[:, :, None, :]).clamp(max=LOG_CAP)) * inc
            Ssum = Lt.sum(-1)
            alpha = (1.0 - Nt)[:, :, None, :] * torch.exp(Ssum[..., None] - Lt)
            mA = mt * alpha
            sum_mA = mA.sum(-1)
            phi = mA / (sum_mA[..., None] + EPS)
            sum_m_other = m_rowsum[:, None, :e, None] - mt
            zeta = 1.0 - (sum_mA[..., None] - mA) / (sum_m_other + EPS)
            yes = phi * zeta
            no = 1.0 - alpha
            mu = mt * th_s[:, a:e, None, :e]
            gate = eta[:, None, :e, None] * mu * incl[a:e, :e].to(h.dtype)[None, :, :, None] * inc
            yG_rows.append(torch.stack([aggregate(gate * yes, None, (2, 3)), aggregate(gate * no, None, (2, 3))], -1))
        yn = torch.cat(yG_rows, 1)
        yG, nG = yn[..., 0], yn[..., 1]
        ys = 1.0 - (1.0 - y1) * (1.0 - yG)
        ns = 1.0 - (1.0 - n1) * (1.0 - nG)
        nus = (1.0 - ys) * (1.0 - ns)
        tot = ys + ns + nus
        ys_, ns_, nus_ = ys / tot, ns / tot, nus / tot
        split = 4.0 * q * (1.0 - q) * cc * (w * (v[..., 0] + v[..., 1]))[:, None, :]
        amb = aggregate(split, mask_ti, (2,))
        f = torch.stack([ys_, ns_, nus_, amb], dim=-1)
        j = self.Wout(f)
        public = dict(kp=kp, ks=ks, kc=kc, kq=kq, kd=kd, km=km, w=w, v=v, eta=eta, Omega=Om, sigma=sigma, tau=tau, m=m)
        return j, public
