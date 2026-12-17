"""Commands that answer from what the workspace tracks without printing all of it: `search`, and the later
`context`, `pin`, `note`, `journal` and `index` (docs/design: tracking at scale)."""

from __future__ import annotations


def cmd_context(a):
    from .context import cli_context

    cli_context(a)


def cmd_note(a):
    from .notes import cli_note

    cli_note(a)


def cmd_journal(a):
    from .notes import cli_journal

    cli_journal(a)


def cmd_pin(a):
    from .pins import cli_pin

    cli_pin(a)


def cmd_search(a):
    from .search import cli_search

    cli_search(a)
