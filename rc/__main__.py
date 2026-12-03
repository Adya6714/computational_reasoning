"""Allow ``python -m rc`` and ``python -m rc.cli`` via package entry."""

from __future__ import annotations

from rc.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
