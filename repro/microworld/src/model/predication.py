"""述定を局所性の単位にする構造の注意のマスク。

述定の区切りは、句点の記号の同一性から決まる外から与える構造である ( bootstrap )。
区切りを返す関数は `DELIMITER` の一つの名前に集め、差し替えると順方向が差し替えた区切りに従って動く。
"""
from __future__ import annotations

import torch

from ..world import vocab as V

PERIOD_ID = V.ID["。"]


def delimit_by_period(ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """bootstrap: 区切りを句点の位置として外から与える。

    戻り値は ( 述定の番号 sigma、句点の位置の集合 Pi )。sigma(t) は位置 t より前の句点の数で、句点は自分で終わる述定に属する。
    """
    is_period = ids == PERIOD_ID
    sigma = torch.cumsum(is_period.long(), 1) - is_period.long()
    return sigma, is_period


def delimit_whole_document(ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """検査用の区切り: 文書全体を 1 述定、Pi を全位置とする ( 構造を除いた順方向が構造の無い順方向に一致する )。"""
    return torch.zeros_like(ids), torch.ones_like(ids, dtype=torch.bool)


DELIMITER = delimit_by_period


def set_delimiter(fn) -> None:
    global DELIMITER
    DELIMITER = fn


def local_mask(sigma: torch.Tensor) -> torch.Tensor:
    """述定のマスク ( 文法の層と層 A ): 位置 t は、同じ述定の番号の先行位置と位置 0 だけを見る。"""
    T = sigma.shape[1]
    causal = torch.ones(T, T, dtype=torch.bool, device=sigma.device).tril()
    same = sigma[:, :, None] == sigma[:, None, :]
    bos = torch.zeros(T, dtype=torch.bool, device=sigma.device)
    bos[0] = True
    return ((same | bos[None, None, :]) & causal)[:, None]


def pi_mask(pi: torch.Tensor) -> torch.Tensor:
    """Pi 内の因果注意 ( 汎用部と層 B ): 句点の位置は Pi0 ( 句点の位置と位置 0 ) の先行位置と自分自身を見る。句点でない位置は自分自身だけを見る。"""
    B, T = pi.shape
    causal = torch.ones(T, T, dtype=torch.bool, device=pi.device).tril()
    pi0 = pi.clone()
    pi0[:, 0] = True
    eye = torch.eye(T, dtype=torch.bool, device=pi.device)
    to_pi0 = pi[:, :, None] & pi0[:, None, :] & causal
    return (to_pi0 | eye)[:, None]


def masks(ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    sigma, pi = DELIMITER(ids)
    return local_mask(sigma), pi_mask(pi)


def question_period(ids_row: list[int], first_diff: int) -> int:
    """差分の記号を含む述定の句点の位置 ( 差分の最初の位置以降で最初の句点 )。"""
    sigma, pi = DELIMITER(torch.tensor([ids_row]))
    for t in range(first_diff, len(ids_row)):
        if bool(pi[0, t]):
            return t
    raise ValueError("差分の記号を含む述定の句点が無い")
