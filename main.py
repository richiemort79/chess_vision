#!/usr/bin/env python3
"""
chess_vision CLI

Usage:
    python main.py <image> [--debug] [--threshold INT] [--size INT]

Examples:
    python main.py samples/board.jpg
    python main.py samples/board.jpg --debug
    python main.py samples/board.jpg --threshold 400 --size 640
"""

import argparse
import chess_vision as cv_lib


def main():
    parser = argparse.ArgumentParser(description="Detect occupied squares on a chessboard image.")
    parser.add_argument("image", help="Path to the input image")
    parser.add_argument("--debug", action="store_true", help="Show intermediate images")
    parser.add_argument("--threshold", type=int, default=500,
                        help="Variance threshold for occupied/empty (default: 500)")
    parser.add_argument("--size", type=int, default=800,
                        help="Warped board size in pixels (default: 800)")
    args = parser.parse_args()

    cv_lib.DEBUG = args.debug

    warped, occupancy = cv_lib.process_board(
        args.image,
        cell_threshold=args.threshold,
        board_size=args.size,
    )

    print_header()
    cv_lib.print_board(occupancy)

    occupied = sum(occupancy.values())
    print(f"\n{occupied} squares occupied, {64 - occupied} empty")


def print_header():
    print("\n  a b c d e f g h")
    print(" +" + "-" * 17 + "+")


if __name__ == "__main__":
    main()
