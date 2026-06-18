# chess_vision

Detects a chessboard in a photo, corrects perspective, and classifies each square as occupied or empty.

## Requirements

- Python 3.7+
- OpenCV
- NumPy

```bash
pip install -r requirements.txt
```

On Raspbian, prefer the system package to avoid a slow pip build:

```bash
sudo apt install python3-opencv
```

## Usage

```bash
python main.py samples/board.jpg
```

With debug windows (shows each pipeline stage, press any key to advance):

```bash
python main.py samples/board.jpg --debug
```

Tune the variance threshold if results are wrong (lower = more sensitive):

```bash
python main.py samples/board.jpg --threshold 400
```

## Output

```
  a b c d e f g h
 +-----------------+
X X X X X X X X
X X X X X X X X
. . . . . . . .
. . . . . . . .
. . . . . . . .
. . . . . . . .
X X X X X X X X
X X X X X X X X

32 squares occupied, 32 empty
```

`X` = occupied, `.` = empty. Row 0 is the top of the image.

## Pipeline

1. **Edge detection** — Canny edges after Gaussian blur
2. **Corner detection** — largest quadrilateral contour
3. **Perspective warp** — 4-point transform to 800×800 square
4. **Grid slicing** — 64 equal cell crops
5. **Occupancy classification** — pixel variance on centre 60% of each cell

## Tuning

- `--threshold` — main dial; run with `--debug` and inspect variance printout in the source
- `--size` — warped board resolution; 800 is fine for most cameras
- For headless use (SSH, Raspbian without display), omit `--debug` and results go to stdout only

## Files

```
chess_vision.py   core pipeline functions
main.py           CLI entry point
requirements.txt  pip dependencies
samples/          put test images here
```
