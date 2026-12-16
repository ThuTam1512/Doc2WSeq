from __future__ import annotations

from .core.application import main
def cli() -> int:
    """Runs the headless CLI pipeline."""
    return int(main())


if __name__ == "__main__":
    raise SystemExit(cli())
