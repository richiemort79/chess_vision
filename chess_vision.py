import cv2
import numpy as np

DEBUG = False


def show(title, img):
    """Display an image if DEBUG is enabled. Press any key to continue."""
    if not DEBUG:
        return
    cv2.imshow(title, img)
    cv2.waitKey(0)
    cv2.destroyWindow(title)


def order_corners(pts):
    """Order four points as: top-left, top-right, bottom-right, bottom-left."""
    pts = pts.reshape(4, 2)
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]   # top-left
    rect[2] = pts[np.argmax(s)]   # bottom-right
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # top-right
    rect[3] = pts[np.argmax(diff)]  # bottom-left
    return rect


def find_board_corners(img):
    """
    Detect the four corners of a chessboard in an image.
    Returns ordered corners as float32 array, or None if not found.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    edges = cv2.Canny(blurred, 30, 120)
    show("1 - edges", edges)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            debug = img.copy()
            cv2.drawContours(debug, [approx], -1, (0, 255, 0), 3)
            show("2 - corners found", debug)
            return order_corners(approx.astype("float32"))

    return None


def warp_board(img, corners, size=800):
    """Perspective-warp the detected board region to a square image."""
    dst = np.array([
        [0, 0],
        [size - 1, 0],
        [size - 1, size - 1],
        [0, size - 1]
    ], dtype="float32")
    M = cv2.getPerspectiveTransform(corners, dst)
    return cv2.warpPerspective(img, M, (size, size))


def extract_cells(board_img, n=8):
    """Slice a warped board image into an n×n dict of cell images."""
    h, w = board_img.shape[:2]
    ch, cw = h // n, w // n
    cells = {}
    for row in range(n):
        for col in range(n):
            y, x = row * ch, col * cw
            cells[(row, col)] = board_img[y:y + ch, x:x + cw]
    return cells


def is_occupied(cell, threshold=500):
    """
    Classify a cell as occupied or empty using pixel variance.
    Uses the centre 60% of the cell to avoid grid-line edges.
    Tune threshold to your lighting conditions.
    """
    h, w = cell.shape[:2]
    margin_y, margin_x = int(h * 0.2), int(w * 0.2)
    centre = cell[margin_y:h - margin_y, margin_x:w - margin_x]
    gray = cv2.cvtColor(centre, cv2.COLOR_BGR2GRAY) if centre.ndim == 3 else centre
    return float(gray.var()) > threshold


def process_board(image_path, cell_threshold=500, board_size=800):
    """
    Full pipeline: load image → detect board → warp → grid → classify.

    Returns:
        warped      -- the perspective-corrected board image
        occupancy   -- dict mapping (row, col) → True/False
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")

    corners = find_board_corners(img)
    if corners is None:
        raise ValueError("Could not find a quadrilateral board outline.")

    warped = warp_board(img, corners, size=board_size)
    show("3 - warped", warped)

    # Draw and show the grid overlay
    grid_debug = warped.copy()
    cell_px = board_size // 8
    for i in range(9):
        cv2.line(grid_debug, (i * cell_px, 0), (i * cell_px, board_size), (0, 255, 0), 1)
        cv2.line(grid_debug, (0, i * cell_px), (board_size, i * cell_px), (0, 255, 0), 1)
    show("4 - grid", grid_debug)

    cells = extract_cells(warped)
    occupancy = {
        pos: is_occupied(cell, threshold=cell_threshold)
        for pos, cell in cells.items()
    }
    return warped, occupancy


def print_board(occupancy):
    """Print the occupancy grid to stdout."""
    for row in range(8):
        print(" ".join("X" if occupancy[(row, col)] else "." for col in range(8)))
