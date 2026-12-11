import pytest
from vision.geometry import *
from schemas.models import Zone

SQUARE = [(0.2, 0.2), (0.6, 0.2), (0.6, 0.6), (0.2, 0.6)]

def test_point_inside_outside_edge():
    assert point_in_polygon((0.4, 0.4), SQUARE)
    assert not point_in_polygon((0.8, 0.8), SQUARE)
    assert point_in_polygon((0.2, 0.4), SQUARE)          # on edge

def test_concave_polygon():
    L = [(0, 0), (1, 0), (1, 0.3), (0.3, 0.3), (0.3, 1), (0, 1)]
    assert point_in_polygon((0.1, 0.8), L)
    assert not point_in_polygon((0.8, 0.8), L)

def test_resize_invariance():
    """Draw on a 640x360 preview; detect on 1920x1080 source: same answer."""
    poly = polygon_px_to_norm([(128, 72), (384, 72), (384, 216), (128, 216)], 640, 360)
    bbox_full = (800, 400, 1000, 600)                     # px in 1920x1080
    z = Zone(name="gate", polygon=poly)
    b = bbox_px_to_norm(bbox_full, 1920, 1080)
    assert zones_for_bbox(b, [z]) == ["gate"]
    b_small = bbox_px_to_norm((266, 133, 333, 200), 640, 360)   # same box on preview
    assert zones_for_bbox(b_small, [z]) == ["gate"]

def test_footpoint_used_not_centre():
    z = Zone(name="z", polygon=SQUARE)
    bbox = (0.3, 0.4, 0.5, 0.7)      # centre y=0.55 inside, feet y=0.7 outside
    assert zones_for_bbox(bbox, [z]) == []

def test_no_zones_is_fine():
    assert zones_for_bbox((0, 0, 1, 1), []) == []

def test_invalid_polygons():
    with pytest.raises(ValueError): Zone(name="a", polygon=[(0, 0), (1, 1)])
    with pytest.raises(ValueError): Zone(name="a", polygon=[(0, 0), (0.5, 0.5), (1, 1)])  # collinear
    with pytest.raises(ValueError): Zone(name="a", polygon=[(0, 0), (2, 0), (1, 1)])      # out of range
