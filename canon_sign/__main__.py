"""
CanonSign package entry point.

Allows running as:
    python -m canon_sign --dummy
    python -m canon_sign --config path/to/config.yaml
"""

from .train import main

if __name__ == "__main__":
    main()
