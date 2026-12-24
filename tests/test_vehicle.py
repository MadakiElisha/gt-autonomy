from dataclasses import replace

import pytest

from gt_autonomy.grip import G, Car, max_lateral
from gt_autonomy.vehicle import (Chassis, State, cornering_limit, power_slide,
                                 simulate, step)

CAR, CH = Car(), Chassis()


def worst_slide(**kwargs):
    log = power_slide(CAR, CH, **kwargs)
    return max(abs(s.sideslip) for _, s in log) * 57.3


def test_no_steering_means_a_straight_line():
    s = simulate(CAR, CH, State(vx=30), lambda t, s: (0, 0.5, 0), 2.0)[-1][1]
    assert abs(s.y) < 1e-9 and abs(s.yaw) < 1e-9


def test_left_and_right_are_mirror_images():
    left = simulate(CAR, CH, State(vx=30), lambda t, s: (0.03, 0.2, 0), 2.0)[-1][1]
    right = simulate(CAR, CH, State(vx=30), lambda t, s: (-0.03, 0.2, 0), 2.0)[-1][1]
    assert left.y > 0
    assert left.x == pytest.approx(right.x)
    assert left.y == pytest.approx(-right.y)


def test_coasting_loses_speed_and_braking_stops_the_car():
    assert step(CAR, CH, State(vx=50)).vx < 50
    stop = simulate(CAR, CH, State(vx=200 / 3.6), lambda t, s: (0, 0, 1), 6.0)
    assert min(s.vx for _, s in stop) < 1.0


@pytest.mark.parametrize("kmh", [100, 150, 200])
def test_cornering_agrees_with_step_1(kmh):
    """The moving car should get close to the steady-state limit, never past it."""
    predicted = max_lateral(CAR, kmh / 3.6)[0] / G
    assert 0.93 * predicted < cornering_limit(CAR, CH, kmh / 3.6) <= predicted


def test_too_much_throttle_spins_the_car_and_countersteer_catches_it():
    assert worst_slide(throttle=0.2) < 5
    assert worst_slide(throttle=0.5) > 60
    assert worst_slide(throttle=0.5, countersteer=1.0) < 10


def test_results_do_not_depend_on_the_time_step():
    ends = []
    for dt in (0.002, 0.001):
        ends.append(simulate(CAR, CH, State(vx=30),
                             lambda t, s: (0.04, 0.2, 0), 2.0, dt)[-1][1])
    assert ends[0].x == pytest.approx(ends[1].x, abs=0.01)
    assert ends[0].y == pytest.approx(ends[1].y, abs=0.01)


def test_less_grip_lowers_the_cornering_limit():
    slippery = replace(CAR, mu0=0.85 * CAR.mu0)
    assert cornering_limit(slippery, CH, 40) < cornering_limit(CAR, CH, 40)
