"""Load the YAML configuration files and resolve project paths."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Config:
    root: Path
    project: dict
    hybrid: dict
    baselines: dict

    def path(self, *parts: str) -> Path:
        return self.root.joinpath(*parts)

    @property
    def class_names(self) -> list[str]:
        return list(self.project["dataset"]["class_names"])

    @property
    def seed(self) -> int:
        return int(self.project["split"]["seed"])


def load_config(root: Path | str = ".") -> Config:
    root = Path(root).resolve()

    def read(name: str) -> dict:
        file = root / "configs" / name
        if not file.is_file():
            raise FileNotFoundError(f"configuration file not found: {file}")
        return yaml.safe_load(file.read_text(encoding="utf-8"))

    project = read("project.yaml")
    split = project["split"]
    total = sum(split[f"{k}_fraction"] for k in ("train", "validation", "test"))
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"split fractions must sum to 1, got {total}")
    return Config(root, project, read("hybrid_cnn.yaml"), read("baselines.yaml"))
