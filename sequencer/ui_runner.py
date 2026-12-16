from __future__ import annotations

from .ui import launch_app


def main() -> None:
    """Launches the Tkinter GUI by delegating to the sequencer.ui.launch_app function."""
    launch_app()


if __name__ == "__main__":
    main()
