"""Command-line entry point for the stop-sign preprocessing pipeline."""

from __future__ import annotations

import argparse

from preprocessing import PreprocessConfig, preprocess_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="input image path")
    parser.add_argument("output", help="output image path")
    parser.add_argument("--max-side", type=int, default=900)
    parser.add_argument(
        "--weather",
        choices=("auto", "clear", "rain", "fog", "snow", "low_light", "overcast"),
        default="auto",
    )
    parser.add_argument("--gamma", type=float)
    parser.add_argument("--no-white-balance", action="store_true")
    args = parser.parse_args()

    result = preprocess_file(
        args.input,
        args.output,
        PreprocessConfig(
            max_side=args.max_side,
            weather=args.weather,
            gamma=args.gamma,
            white_balance=not args.no_white_balance,
        ),
    )
    width, height = result.bgr.shape[1], result.bgr.shape[0]
    print(f"processed {width}x{height}; weather={result.weather}; scale={result.scale:.6f}")


if __name__ == "__main__":
    main()
