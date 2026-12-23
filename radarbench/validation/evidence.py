"""Pass marks and results: where they live, and how a score is held against them.

Every real-data claim has a folder ``tests/evidence/<topic>/`` with a *bar* (the pass marks, committed before the
recordings were scored) and the stored results; ``tests/evidence/README.md`` explains the files. They are part of the
repository, not of the installed package, so these functions need a source checkout.

>>> v = Verdict()
>>> v.at_least("objects named correctly", 0.81, 0.70)
>>> v.at_most("speed error, m/s", 0.06, 0.05)
>>> v.missed
[('speed error, m/s', False, 0.06, 0.05)]
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: ``(rule, met?, measured, limit)``
Rule = tuple[str, bool, float, float]


def load(path) -> dict:
    """A JSON file of the repository (``"tests/evidence/roadusers/bar.json"``), or any other path."""
    path = Path(path)
    return json.loads((path if path.is_absolute() else ROOT / path).read_text(encoding="utf-8"))


class Verdict:
    """Collects rules in order. A bar passes only if :attr:`missed` is empty."""

    def __init__(self):
        self.rules: list[Rule] = []

    def at_least(self, name: str, measured: float, limit: float, strict: bool = False) -> None:
        """``strict``: the limit itself does not pass."""
        self.rules.append(
            (name, bool(measured > limit if strict else measured >= limit), float(measured), float(limit))
        )

    def at_most(self, name: str, measured: float, limit: float) -> None:
        self.rules.append((name, bool(measured <= limit), float(measured), float(limit)))

    @property
    def missed(self) -> list[Rule]:
        return [r for r in self.rules if not r[1]]
