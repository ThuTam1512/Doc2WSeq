from __future__ import annotations

import sys


def main() -> None:
    """Launches the GUI by default, or runs the headless CLI pipeline when --cli is passed."""
    if "--cli" in sys.argv:
        sys.argv.remove("--cli")
        from sequencer.core.application import main as cli_main
        raise SystemExit(cli_main())

    from sequencer.ui.tk_app import launch_app
    launch_app()


if __name__ == "__main__":
    main()
