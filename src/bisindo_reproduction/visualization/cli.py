"""CLI for raw extraction visual inspection."""

from __future__ import annotations

import argparse

from .raw_overlay import render_contact_sheet


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render raw .pose landmarks over source video frames")
    parser.add_argument("--video", required=True)
    parser.add_argument("--pose", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--frames", nargs="*", type=int, default=None)
    args = parser.parse_args(argv)
    indices = render_contact_sheet(
        args.video,
        args.pose,
        args.output,
        frame_indices=args.frames,
    )
    print(f"Rendered frames: {', '.join(str(index) for index in indices)}")
    print(f"Output: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
