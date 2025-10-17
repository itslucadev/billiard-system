from dataclasses import dataclass
from functools import lru_cache

import cv2 as cv
import numpy as np

from modules.table import Table

# =========================
# Linien-Helfer
# =========================


@dataclass(frozen=True)
class Line:
    a: float
    b: float
    rho: float
    theta: float
    pts: tuple[int, int, int, int]


@lru_cache(maxsize=4096)
def get_rho_theta(x1, y1, x2, y2):
    """Endpunkte -> (rho, theta_normal) in Normalform (ax + by = rho)."""
    dx, dy = x2 - x1, y2 - y1
    theta = np.arctan2(dy, dx)
    theta_normal = (theta + np.pi / 2) % np.pi  # 0..π
    rho = x1 * np.cos(theta_normal) + y1 * np.sin(theta_normal)
    return abs(rho), theta_normal


def group_lines_by_orientation(lines):
    """Teile Linien in horizontal/vertikal anhand von theta auf."""
    horizontals, verticals = [], []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        rho, theta = get_rho_theta(x1, y1, x2, y2)
        # vertikal, wenn theta in (30°, 150°)
        if np.deg2rad(30) < theta < np.deg2rad(150):
            verticals.append((rho, theta))
        else:
            horizontals.append((rho, theta))
    return horizontals, verticals


def construct_line(rho, theta, img_shape):
    """(rho, theta) -> Line-Dikt mit (a,b,rho,theta,pts) für Zeichnen & Algebra."""
    a = np.cos(theta)
    b = np.sin(theta)
    x0 = a * rho
    y0 = b * rho
    L = max(img_shape[:2]) * 2
    x1 = int(x0 + L * (-b))
    y1 = int(y0 + L * (a))
    x2 = int(x0 - L * (-b))
    y2 = int(y0 - L * (a))
    return Line(a=a, b=b, rho=rho, theta=theta, pts=(x1, y1, x2, y2))


def reduce_lines_to_4(lines, img_shape):
    """
    Stabil: 2 horizontale + 2 vertikale Hauptlinien.
    Nimmt pro Richtung die beiden Extrem-Lagen (min/max rho).
    """
    horizontals, verticals = group_lines_by_orientation(lines)

    if len(horizontals) < 2 or len(verticals) < 2:
        raise RuntimeError(
            f"Nicht genug Linien pro Richtung: H={len(horizontals)}, V={len(verticals)}"
        )

    horizontals = sorted(horizontals, key=lambda x: x[0])  # nach rho
    verticals = sorted(verticals, key=lambda x: x[0])

    main_h = [horizontals[0], horizontals[-1]]
    main_v = [verticals[0], verticals[-1]]

    h_lines = [construct_line(r, t, img_shape) for (r, t) in main_h]
    v_lines = [construct_line(r, t, img_shape) for (r, t) in main_v]

    return h_lines, v_lines


# =========================
# Ecken & Perspektive
# =========================


def intersect_ab_rho(lineA, lineB):
    """
    Schnittpunkt zweier Linien in Normalform:
    line: a*x + b*y = rho
    """
    a1, b1, r1 = lineA.a, lineA.b, lineA.rho
    a2, b2, r2 = lineB.a, lineB.b, lineB.rho
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-9:
        return None
    x = (b2 * r1 - b1 * r2) / det
    y = (a1 * r2 - a2 * r1) / det
    return np.array([x, y], dtype=np.float32)


def corners_from_hv(h_lines, v_lines):
    """
    Schneide jede horizontale mit jeder vertikalen: 2x2 = 4 Ecken.
    """
    pts = []
    for h in h_lines:
        for v in v_lines:
            p = intersect_ab_rho(h, v)
            if p is not None and np.isfinite(p).all():
                pts.append(p)
    if len(pts) != 4:
        raise RuntimeError(f"Erwartete 4 Ecken, bekommen: {len(pts)}")
    return np.array(pts, dtype=np.float32)


def order_corners_clockwise(pts):
    """
    Sortiere 4 Punkte in Reihenfolge: tl, tr, br, bl.
    Robust über y-Sortierung und x-Links/Rechts-Trennung.
    """
    pts = np.array(pts, dtype=np.float32)
    # nach y sortieren (oben zuerst)
    idx = np.argsort(pts[:, 1])
    top = pts[idx[:2]]
    bottom = pts[idx[2:]]

    # in jeder Zeile nach x sortieren (links, rechts)
    tl, tr = top[np.argsort(top[:, 0])]
    bl, br = bottom[np.argsort(bottom[:, 0])]
    return np.array([tl, tr, br, bl], dtype=np.float32)


@lru_cache(maxsize=1024)
def compute_destination_size(tlx, tly, trx, try_, brx, bry, blx, bly):
    """
    Zielbreite/-höhe aus Kantenlängen ableiten. Hashable args for caching.
    """
    tl = np.array([tlx, tly], dtype=np.float32)
    tr = np.array([trx, try_], dtype=np.float32)
    br = np.array([brx, bry], dtype=np.float32)
    bl = np.array([blx, bly], dtype=np.float32)
    width_top = np.linalg.norm(tr - tl)
    width_bottom = np.linalg.norm(br - bl)
    height_left = np.linalg.norm(bl - tl)
    height_right = np.linalg.norm(br - tr)
    width = int(round(max(width_top, width_bottom)))
    height = int(round(max(height_left, height_right)))
    width = max(width, 1)
    height = max(height, 1)
    return width, height


def warp_perspective(image, src_pts):
    """
    Perspektivische Entzerrung (Bird's-eye) auf rechteckige Fläche.
    """
    ordered = order_corners_clockwise(src_pts)
    ordered_int = ordered.astype(np.int32)
    tl, tr, br, bl = ordered_int
    W, H = compute_destination_size(
        int(tl[0]),
        int(tl[1]),
        int(tr[0]),
        int(tr[1]),
        int(br[0]),
        int(br[1]),
        int(bl[0]),
        int(bl[1]),
    )
    print(f"Destination size: {W}x{H}")
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype=np.float32)
    M = cv.getPerspectiveTransform(ordered, dst)
    warped = cv.warpPerspective(image, M, (W, H))
    return warped, ordered, dst, M


# =========================
# Main
# =========================


def main():
    # Step 1: Load table_gray from assets
    image_path = "assets/table_gray.png"
    table_gray = cv.imread(image_path)
    if table_gray is None:
        raise FileNotFoundError(f"Could not load image from {image_path}")
    print(f"Loaded image: {table_gray.shape}")

    # Step 2: Initialize Table class from modules/table.py
    table = Table(table_gray)
    if not table.is_ready():
        print("Error: Table initialization failed")
        return
    print("Table initialized successfully")

    # Step 3: Get the contour of the table
    table_contour = table.table_contour
    if table_contour is None:
        print("Error: No table contour found")
        return

    print(f"Table contour found with {len(table_contour)} points")
    black_frame = np.zeros_like(table_gray)

    contour_frame = table_gray.copy()

    cv.drawContours(contour_frame, [table_contour], -1, (255, 255, 255), 2)
    cv.drawContours(black_frame, [table_contour], -1, (255, 255, 255), 2)

    # Convert to grayscale for Hough transform
    gray_contour = cv.cvtColor(black_frame, cv.COLOR_BGR2GRAY)

    # Step 5: Apply Probabilistic Hough Line Transform to the image
    lines = cv.HoughLinesP(
        gray_contour,
        rho=1,
        theta=np.pi / 180,
        threshold=50,
        minLineLength=200,
        maxLineGap=10,
    )

    input_lines = table_gray.copy()
    for line in lines:
        x1, y1, x2, y2 = line[0]
        cv.line(input_lines, (x1, y1), (x2, y2), (0, 255, 0), 2)

    if lines is None or len(lines) < 4:
        print("No or too few lines detected")
        return

    # Reduce to 4 (2 horizontal, 2 vertical)
    h_lines, v_lines = reduce_lines_to_4(lines, table_gray.shape)

    if len(h_lines) != 2 or len(v_lines) != 2:
        print("Reducing lines to 4 failed")
        exit(1)

    # Visualisierung: Hauptlinien
    output_lines = table_gray.copy()
    for L in h_lines + v_lines:
        x1, y1, x2, y2 = L.pts
        cv.line(output_lines, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Schnittpunkte (Ecken)
    corners = corners_from_hv(h_lines, v_lines)
    ordered = order_corners_clockwise(corners)

    # Visualisierung: Ecken
    output_corners = output_lines.copy()
    for x, y in ordered:
        cv.circle(output_corners, (int(x), int(y)), 10, (0, 0, 255), -1)

    # Perspektivische Entzerrung
    warped, ordered_src, dst_pts, M = warp_perspective(table_gray, corners)

    # Anzeigen
    cv.imshow("Contour (mask)", contour_frame)
    cv.imshow("Input Lines", input_lines)
    cv.imshow("Main Lines (2H+2V)", output_lines)
    # cv.imshow("Corners (ordered tl,tr,br,bl)", output_corners)
    # cv.imshow("Warped (Top-Down)", warped)

    print("Ordered corners (tl, tr, br, bl):")
    for i, p in enumerate(ordered):
        print(f"{i}: {p}")

    print("Press any key to exit...")
    cv.waitKey(0)
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
