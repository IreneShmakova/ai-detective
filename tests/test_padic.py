import pytest

from src.padic import (
    code_of, path_of, path_to_code,
    padic_distance_from_codes, padic_distance_from_paths,
)


def test_same_path_distance_zero():
    for x in range(27):
        assert padic_distance_from_codes(x, x) == 0.0


def test_difference_on_a0():
    # (0,0,0) vs (1,0,0): различие на a0 → расстояние 1
    assert padic_distance_from_paths((0, 0, 0), (1, 0, 0)) == 1.0


def test_difference_on_a1():
    # (0,0,0) vs (0,1,0): совпадает только a0 → 1/3
    assert padic_distance_from_paths((0, 0, 0), (0, 1, 0)) == pytest.approx(1 / 3)


def test_difference_on_a2():
    # (0,0,0) vs (0,0,1): совпадают a0, a1 → 1/9
    assert padic_distance_from_paths((0, 0, 0), (0, 0, 1)) == pytest.approx(1 / 9)


def test_ultrametric_inequality():
    for x in range(27):
        for y in range(27):
            for z in range(27):
                assert padic_distance_from_codes(x, z) <= max(
                    padic_distance_from_codes(x, y),
                    padic_distance_from_codes(y, z),
                ) + 1e-12


def test_code_roundtrip():
    for a0 in range(3):
        for a1 in range(3):
            for a2 in range(3):
                c = code_of(a0, a1, a2)
                assert path_of(c) == (a0, a1, a2)
                assert path_to_code((a0, a1, a2)) == c