import cv2
import numpy as np

DEBUG = False

def show(window_name, image):
    """Displays window only if DEBUG is True and waits for a keypress."""
    if DEBUG:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 640, 480)
        cv2.imshow(window_name, image)
        print(f"[DEBUG] Showing '{window_name}'. Click the image window and press ANY KEY to proceed...")
        cv2.waitKey(0)  # Holds window open and processes graphic updates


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
    Detect chessboard corners by isolating the outer cream border silhouette
    and scaling inward to the 8x8 playing grid. Bypasses all piece interference.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Smooth out text and small edge lines
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    
    # Separate the bright cream board instantly from the dark table
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    show("1 - edges", thresh)

    # Grab external contours only (ignores all inner lines and grid details)
    raw_contours = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = raw_contours[0] if len(raw_contours) == 2 else raw_contours[1]

    if not contours:
        print("[ERROR] Could not isolate the board silhouette.")
        return None

    # The board is the largest bright object found
    largest_contour = max(contours, key=cv2.contourArea)

    # Extract the 4 extreme outer corners of the physical plastic board
    pts = largest_contour.reshape(-1, 2)
    outer_rect = np.zeros((4, 2), dtype="float32")
    
    s = pts.sum(axis=1)
    outer_rect[0] = pts[np.argmin(s)]   # top-left
    outer_rect[2] = pts[np.argmax(s)]   # bottom-right
    
    diff = np.diff(pts, axis=1)
    outer_rect[1] = pts[np.argmin(diff)]  # top-right
    outer_rect[3] = pts[np.argmax(diff)]  # bottom-left

    # Bilinear interpolation helper to map coordinates inward
    def get_quad_point(rect, u, v):
        tl, tr, br, bl = rect[0], rect[1], rect[2], rect[3]
        top = tl + u * (tr - tl)
        bottom = bl + u * (br - bl)
        return top + v * (bottom - top)

    # Standard board layout: 8 playing squares + two 0.5-square margins = 9 units wide total.
    # The active playing field lives perfectly between 0.5/9 and 8.5/9!
    u_min, u_max = 0.1 / 9.0, 8.9 / 9.0
    v_min, v_max = 0.1 / 9.0, 8.9 / 9.0

    grid_corners = np.array([
        get_quad_point(outer_rect, u_min, v_min),  # top-left
        get_quad_point(outer_rect, u_max, v_min),  # top-right
        get_quad_point(outer_rect, u_max, v_max),  # bottom-right
        get_quad_point(outer_rect, u_min, v_max)   # bottom-left
    ], dtype="float32")

    # Debug Visualization
    debug_view = img.copy()
    # Blue line shows the detected physical outer board edge
    cv2.drawContours(debug_view, [outer_rect.astype(int)], -1, (255, 0, 0), 2)
    # Green line and red dots show the calculated active playing grid
    for pt in grid_corners:
        cv2.circle(debug_view, tuple(pt.astype(int)), 10, (0, 0, 255), -1)
    cv2.drawContours(debug_view, [grid_corners.astype(int)], -1, (0, 255, 0), 3)

    show("2 - corners found", debug_view)
    return grid_corners

    print("[ERROR] Could not find enough valid internal squares to map the board.")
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
    """Classify a cell as occupied or empty using pixel variance."""
    h, w = cell.shape[:2]
    margin_y, margin_x = int(h * 0.2), int(w * 0.2)
    centre = cell[margin_y:h - margin_y, margin_x:w - margin_x]
    gray = cv2.cvtColor(centre, cv2.COLOR_BGR2GRAY) if centre.ndim == 3 else centre
    return float(gray.var()) > threshold
    
    print(f"square score: {score:.1f}")


def process_board(image_path, cell_threshold=500, board_size=800):
    """Full processing pipeline loop."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")

    corners = find_board_corners(img)
    if corners is None:
        raise ValueError("Could not find a quadrilateral board outline.")

    warped = warp_board(img, corners, size=board_size)
    show("3 - warped", warped)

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
    
    if DEBUG:
        cv2.destroyAllWindows()
        
    return warped, occupancy


def print_board(occupancy):
    """Print the occupancy grid to stdout."""
    for row in range(8):
        print(" ".join("X" if occupancy[(row, col)] else "." for col in range(8)))
