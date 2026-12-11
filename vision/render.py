"""Zone and detection overlays for stored video frames."""
import cv2
import numpy as np

def overlay(img: np.ndarray, zones=(), detections=(), alert_zones=()) -> np.ndarray:
    """Draw zone polygons + labelled boxes using NORMALISED coords, so it works at any resolution."""
    out = img.copy()
    h, w = out.shape[:2]
    layer = out.copy()
    for z in zones:
        pts = np.array([[int(x * w), int(y * h)] for x, y in z.polygon], np.int32)
        col = (60, 60, 230) if z.name in alert_zones else (230, 160, 40)
        cv2.fillPoly(layer, [pts], col)
        cv2.polylines(out, [pts], True, col, 2, cv2.LINE_AA)
        cv2.putText(out, z.name, (pts[:, 0].min() + 4, pts[:, 1].min() + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    out = cv2.addWeighted(layer, 0.2, out, 0.8, 0)
    for d in detections:
        if not d.bbox:
            continue
        x1, y1, x2, y2 = (int(v) for v in (d.bbox[0] * w, d.bbox[1] * h, d.bbox[2] * w, d.bbox[3] * h))
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 255), 1)
        tag = " ".join(p for p in [d.track_id or d.object_class] if p)
        cv2.putText(out, tag, (x1, max(y1 - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
    return out


def draw_pending(img: np.ndarray, points_px) -> np.ndarray:
    out = img.copy()
    for i, p in enumerate(points_px):
        point = (int(p[0]), int(p[1]))
        cv2.circle(out, point, 6, (0, 220, 255), -1)
        cv2.circle(out, point, 8, (8, 30, 50), 1)
        cv2.putText(out, str(i + 1), (point[0] + 9, point[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1, cv2.LINE_AA)
        if i:
            cv2.line(out, (int(points_px[i - 1][0]), int(points_px[i - 1][1])), (int(p[0]), int(p[1])), (0, 0, 255), 2)
    if len(points_px) > 2:
        cv2.line(out, (int(points_px[-1][0]), int(points_px[-1][1])), (int(points_px[0][0]), int(points_px[0][1])), (0, 0, 255), 1)
    return out
