from __future__ import annotations

import re
from dataclasses import dataclass

from ..model.model import ABSOLUTE, NO_POSITION

LEARNERS = ("M", "PC")
MODES = ("normal", "NC1", "NC2")
POSITION_DIGIT = {ABSOLUTE: "0", NO_POSITION: "1"}
DIGIT_POSITION = {v: k for k, v in POSITION_DIGIT.items()}
_NAME = re.compile(r"^(M|PC)([01])(U)?(NC1|NC2)?$")


@dataclass(frozen=True)
class Cond:
    learner: str
    position: str
    mode: str = "normal"
    unit: bool = False

    def __post_init__(self) -> None:
        assert self.learner in LEARNERS and self.position in POSITION_DIGIT and self.mode in MODES
        assert not (self.unit and self.learner == "PC"), "述定を局所性の単位にする構造は種なしの主モデルの軸"

    @property
    def name(self) -> str:
        return f"{self.learner}{POSITION_DIGIT[self.position]}" + ("U" if self.unit else "") + ("" if self.mode == "normal" else self.mode)

    @property
    def flags(self) -> bool:
        return self.learner == "PC"


def parse(name: str) -> Cond:
    m = _NAME.match(name)
    if m is None:
        raise ValueError(f"条件の名前の形が一致しない: {name!r}")
    return Cond(m.group(1), DIGIT_POSITION[m.group(2)], m.group(4) or "normal", unit=m.group(3) == "U")
