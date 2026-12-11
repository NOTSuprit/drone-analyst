"""Zone geometry in NORMALISED coordinates (0..1). Because everything is relative to
frame size, polygons drawn on a downscaled preview apply unchanged to the full-res video."""


def px_to_norm(x: float, y: float, width: int, height: int) -> tuple[float, float]:
    if width <= 0 or height <= 0:
        raise ValueError("width/height must be positive")
    return (min(max(x / width, 0.0), 1.0), min(max(y / height, 0.0), 1.0))


def polygon_px_to_norm(points_px, width: int, height: int):
    """`width`/`height` = size of the image the user drew on (canvas), not the source video."""
    return [px_to_norm(x, y, width, height) for x, y in points_px]


def bbox_px_to_norm(bbox_px, width: int, height: int):
    x1, y1, x2, y2 = bbox_px
    return (*px_to_norm(x1, y1, width, height), *px_to_norm(x2, y2, width, height))


def footpoint(bbox_norm):
    """Bottom-centre of the box: where the object touches the ground plane."""
    x1, y1, x2, y2 = bbox_norm
    return ((x1 + x2) / 2, max(y1, y2))


def point_in_polygon(pt, polygon, eps: float = 1e-9) -> bool:
    """Ray casting; points on an edge count as inside."""
    x, y = pt
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
        if abs(cross) <= eps and min(x1, x2) - eps <= x <= max(x1, x2) + eps \
                and min(y1, y2) - eps <= y <= max(y1, y2) + eps:
            return True
        if (y1 > y) != (y2 > y):
            if x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
                inside = not inside
    return inside


def zones_for_bbox(bbox_norm, zones) -> list[str]:
    """Names of zones containing the object's footpoint. Empty list if no zones exist."""
    fp = footpoint(bbox_norm)
    return [z.name for z in zones if point_in_polygon(fp, z.polygon)]
