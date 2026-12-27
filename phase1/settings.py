import json
from dataclasses import dataclass
from pathlib import Path

SEEDS = {
    "train": range(10_000_000, 20_000_000),
    "validation": range(20_000_000, 21_000_000),
    "S": range(30_000_000, 30_000_100),
    "L": range(31_000_000, 31_000_030),
}
PROTOCOLS = {"S": dict(max_steps=1700, goal=1), "L": dict(max_steps=15000, goal=0)}


@dataclass(frozen=True)
class Config:
    observation: str = "O1"
    actions: str = "A2"
    reward: str = "R0"
    life_penalty: float = 50
    sticky: float = 0.25
    max_steps: int = 15000
    goal: int = 0

    def __post_init__(self):
        if self.observation not in ("O1", "O2", "O3") or self.actions not in ("A1", "A2"):
            raise ValueError("Unknown observation or action space")
        if self.reward not in ("R0", "R1", "R2", "R3") or not 0 <= self.life_penalty < float("inf"):
            raise ValueError("Invalid reward settings")
        if not 0 <= self.sticky <= 1 or self.max_steps < 1 or self.goal < 0:
            raise ValueError("Invalid ALE or episode settings")

    @classmethod
    def load(cls, path="config/default.json"):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8-sig")))
