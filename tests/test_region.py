import pytest

from congestion import bottom_centre, full_frame_region, parse_roi, point_in_polygon


def test_parse_roi():
    assert parse_roi("0,0 100,0 100,50") == [(0, 0), (100, 0), (100, 50)]


@pytest.mark.parametrize("bad", ["", "0,0 1,1", "a,b 1,1 2,2", "0,0,0 1,1 2,2"])
def test_parse_roi_rejects_malformed(bad):
    with pytest.raises(ValueError):
        parse_roi(bad)


def test_point_in_polygon():
    square = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert point_in_polygon((5, 5), square)
    assert not point_in_polygon((15, 5), square)


def test_point_in_concave_polygon():
    # L-shape: the notch at the top right is outside.
    l_shape = [(0, 0), (5, 0), (5, 5), (10, 5), (10, 10), (0, 10)]
    assert point_in_polygon((2, 2), l_shape)
    assert point_in_polygon((8, 8), l_shape)
    assert not point_in_polygon((8, 2), l_shape)


def test_vehicle_counted_by_where_it_touches_the_road():
    # Box mostly above the region but its bottom edge is inside.
    road = [(0, 100), (200, 100), (200, 200), (0, 200)]
    assert bottom_centre((50, 0, 150, 120), 1280, 720) == (100, 120)
    assert point_in_polygon(bottom_centre((50, 0, 150, 120), 1280, 720), road)


def test_point_on_edge_is_inside():
    square = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert point_in_polygon((5, 10), square)
    assert point_in_polygon((10, 5), square)
    assert point_in_polygon((0, 0), square)


def test_bottom_centre_is_clamped_to_the_frame():
    # Tracker boxes can extend past the frame edge.
    assert bottom_centre((-40, 600, 60, 725), 1280, 720) == (10, 719)


@pytest.mark.parametrize("y2", [700, 719, 720, 725])
def test_vehicle_at_bottom_of_frame_is_in_default_region(y2):
    box = (100, 600, 200, y2)
    assert point_in_polygon(bottom_centre(box, 1280, 720), full_frame_region(1280, 720))


def test_vehicle_at_bottom_of_frame_is_in_region_drawn_to_frame_height():
    # README example: lower half of a 1280x720 video, bottom edge at y=720.
    lower_half = parse_roi("0,360 1280,360 1280,720 0,720")
    assert point_in_polygon(bottom_centre((100, 600, 200, 720), 1280, 720), lower_half)
