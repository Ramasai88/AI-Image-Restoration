"""CLI entrypoint to launch the AI-Powered Old Photo Restoration System."""

from __future__ import annotations

import argparse
import sys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch the AI-Powered Old Photo Restoration System (Gradio UI)."
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Server bind address (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Server port (default: 7860).",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public Gradio share link.",
    )
    return parser.parse_args()


def run() -> int:
    args = parse_args()
    try:
        from app.app import main
    except ImportError as exc:
        print(f"Failed to import application: {exc}", file=sys.stderr)
        return 1

    try:
        main(server_name=args.host, server_port=args.port, share=args.share)
    except ImportError as exc:
        print(f"Missing dependency: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
