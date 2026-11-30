"""工程 A0 の候補の準備: 結び付け段の整合規則の標本 ( シード 140 と 141 ) と、分割点の点の種類の併合の下限 t。"""
from __future__ import annotations

import os
import sys

from ..run import ident as I
from . import arms as A
from . import cands as CD


def main(task: str) -> None:
    import torch
    torch.set_num_threads(1)
    CD.build_bind_rules(task)
    I.j_save(os.path.join(A.REC, f"merge_t_{task}.json"), CD.derive_task(task))


if __name__ == "__main__":
    main(sys.argv[1])
