#!/usr/bin/env python3
"""
Image Annotator - Desktop image annotation tool with SAM integration.

Usage:
    python main.py                      Open the app
    python main.py plot|check|stats ... Batch mode without a window (see --help)
    python main.py studio               Training Studio on its own
    python main.py studio-jobs ...      Training Studio job queue without a window
"""
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

if __name__ == "__main__":
    from src.cli import COMMANDS
    if len(sys.argv) > 1 and sys.argv[1] in COMMANDS:
        from src.cli import main as cli_main
        sys.exit(cli_main(sys.argv[1:]))

    from src.app import main
    main()
