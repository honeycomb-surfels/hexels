#!/usr/bin/env python3
"""Render the Hexel Edge SVGs at their export sizes."""

from pathlib import Path

import cairosvg

ASSETS = Path(__file__).resolve().parent
EXPORTS = {
    "hero": (1600, 720),
    "logo-wordmark": (1152, 280),
    "bee-icon": (1024, 1024),
    "app-icon": (1024, 1024),
}


def main() -> None:
    """Write a PNG next to each source SVG."""
    for name, (width, height) in EXPORTS.items():
        cairosvg.svg2png(
            url=str(ASSETS / f"{name}.svg"),
            write_to=str(ASSETS / f"{name}.png"),
            output_width=width,
            output_height=height,
        )


if __name__ == "__main__":
    main()
