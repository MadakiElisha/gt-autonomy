"""Uses a small made-up track, so it needs no internet."""
import numpy as np
import pytest

from gt_autonomy.grip import Car, max_braking, tyre_peak
from gt_autonomy.mpc import axle_grip, drive_lap, locate, make_plan, two_axle_model
from gt_autonomy.raceline import fixed_balance_braking
from gt_autonomy.track import from_points
from gt_autonomy.vehicle import Chassis, State, derivative

CAR, CH = Car(), Chassis()


@pytest.fixture(scope="module")
def oval():
    u = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    edge = np.full(200, 6.0)
    return from_points(150 * np.cos(u), 60 * np.sin(u), edge, edge, smoothing=0.01)


def test_axle_grip_equals_two_tyres():
    for load, moved in ((6000, 0), (9000, 2000), (14000, 5000)):
        pair = tyre_peak(CAR, load / 2 - moved) + tyre_peak(CAR, load / 2 + moved)
        assert float(axle_grip(CAR, load, moved)) == pytest.approx(pair)


def test_simple_model_agrees_with_the_four_wheel_car():
    """In a moderate corner the driver's model should be close to the real car."""
    vx, vy, r, steer = 40.0, -0.3, 0.25, 0.03
    simple = np.array(two_axle_model(CAR, CH)(
        [0, 0, vx, vy, r, steer, 0.2], [0, 0, 0, 0], 0)[0]).ravel()
    throttle = 0.2e4 * vx / (CAR.power * CAR.driveline_eff)
    full = derivative(CAR, CH, State(vx=vx, vy=vy, r=r, ay=vx * r), steer, throttle, 0)
    assert simple[2] == pytest.approx(full[3], abs=0.3)      # forward, m/s^2
    assert simple[3] == pytest.approx(full[4], abs=0.5)      # sideways, m/s^2
    assert simple[4] == pytest.approx(full[5], abs=0.3)      # turning, rad/s^2


def test_fixed_brake_balance_cannot_beat_a_perfect_one():
    for v in (25, 50, 70):
        assert fixed_balance_braking(CAR, v, 0.6) < max_braking(CAR, v)


def test_locate_finds_a_known_point(oval):
    x, y = oval.offset(np.full(len(oval.x), 2.0))
    for i in (0, 40, len(oval.x) - 1):
        s, n, _ = locate(oval, x[i], y[i], oval.s[i])
        gap = (s - oval.s[i] + oval.length / 2) % oval.length - oval.length / 2
        assert abs(gap) < 0.3
        assert n == pytest.approx(2.0, abs=0.1)


def test_driver_completes_a_clean_lap(oval):
    plan = make_plan(CAR, CH, oval, grip_use=0.8)
    run = drive_lap(CAR, CH, oval, plan)
    assert run.failures == 0
    assert run.off_track < 0
    assert run.lap_time == pytest.approx(plan.time, rel=0.05)
