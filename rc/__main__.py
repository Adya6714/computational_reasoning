"""Allow ``python -m rc`` and ``python -m rc.cli`` via package entry."""

from __future__ import annotations

from rc.cli import app

if __name__ == "__main__":
    app(prog_name="rc")
