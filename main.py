#!/usr/bin/env python3
import argparse
import chess_vision as cv_lib

def main():
    parser = argparse.ArgumentParser(description="Detect occupied squares on a chessboard image.")
    parser.add_argument("image", help="Path to the input image")
    parser.add_argument("--debug", action="store_true", help="Show intermediate images")
    parser.add_argument("--threshold", type=int, default=300,
                        help="Variance threshold for occupied/empty (default: 500)")
    parser.add_argument("--size", type=int, default=800,
                        help="Warped board size in pixels (default: 800)")
    args = parser.parse_args()

    # Pass the debug state to the library module
    cv_lib.DEBUG = args.debug

    try:
        warped, occupancy = cv_lib.process_board(
            args.image,
            cell_threshold=args.threshold,
            board_size=args.size,
        )

        print_header()
        cv_lib.print_board(occupancy)

        occupied = sum(occupancy.values())
        print(f"\n{occupied} squares occupied, {64 - occupied} empty")
        
    except Exception as e:
        print(f"\n[ERROR] {e}")


def print_header():
    print("\n  a b c d e f g h")
    print(" +" + "-" * 17 + "+")


if __name__ == "__main__":
    main()
