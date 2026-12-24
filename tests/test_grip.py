from dataclasses import replace

import pytest

from gt_autonomy.grip import G, Car, max_lateral, self_checks, top_speed


def test_physics_self_checks():
    self_checks(Car())


def test_top_speed_is_plausible_for_gt3():
    assert 260 < top_speed(Car()) * 3.6 < 310


def test_balance_moves_from_rear_to_front_limited():
    assert max_lateral(Car(), 50 / 3.6)[1] == "rear"
    assert max_lateral(Car(), 200 / 3.6)[1] == "front"


@pytest.mark.parametrize("kmh", [50, 150, 250])
def test_less_tyre_grip_means_less_cornering(kmh):
    car = Car()
    slippery = replace(car, mu0=0.85 * car.mu0)
    assert max_lateral(slippery, kmh / 3.6)[0] < max_lateral(car, kmh / 3.6)[0]


def test_cornering_at_150_kmh_has_not_drifted():
    assert max_lateral(Car(), 150 / 3.6)[0] / G == pytest.approx(1.80, abs=0.01)
