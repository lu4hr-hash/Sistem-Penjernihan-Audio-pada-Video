"""Allow running `python -m voice_clarifier`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
