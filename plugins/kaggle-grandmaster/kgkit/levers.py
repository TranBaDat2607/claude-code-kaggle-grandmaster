"""Which kinds of change were tried: the kind of change of each run (``change.kind``, one of ``kgkit.dag.KINDS``).

A run says what it changed when it is logged (``--change-kind``), else takes the kind of the backlog idea it tests
when it is decided (`kgkit exp finish`). A kind is never guessed from the command or the code: on two real ledgers
that guess held the declared kind in 14 of 31 runs.

Standard library only: the grind's brief reads it.
"""

from __future__ import annotations

from . import bias as B
from . import dag as D


def implied_kind(rec: dict) -> str | None:
    """The kind a record is by construction when it declares none: a blend (it is made of other records) or a seed
    re-run."""
    if B.is_stack(rec):
        return "blend"
    return "seed" if rec.get("replica_of") else None


def kind_of(rec: dict) -> str | None:
    """What a run changed: the kind it declared, else the one it is by construction, else None."""
    change = rec.get("change")
    kind = change.get("kind") if isinstance(change, dict) else None
    return kind if kind in D.KINDS else implied_kind(rec)
