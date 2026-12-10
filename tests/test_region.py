import pytest

from congestion import bottom_centre, parse_roi, point_in_polygon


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
    assert bottom_centre((50, 0, 150, 120)) == (100, 120)
    assert point_in_polygon(bottom_centre((50, 0, 150, 120)), road)
