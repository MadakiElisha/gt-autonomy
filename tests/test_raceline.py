"""These use made-up tracks, so they run without the internet."""
import numpy as np
import pytest

from gt_autonomy.grip import Car
from gt_autonomy.raceline import CAR_WIDTH, Limits, fastest_lap, speed_check
from gt_autonomy.track import from_points

LIMITS = Limits(Car())


def ellipse(a, b, width=6.0, points=300):
    u = np.linspace(0, 2 * np.pi, points, endpoint=False)
    edge = np.full(points, width)
    return from_points(a * np.cos(u), b * np.sin(u), edge, edge, smoothing=0.01)


@pytest.fixture(scope="module")
def oval():
    track = ellipse(300, 90)
    return track, fastest_lap(track, LIMITS)


def test_limits_match_step_1():
    assert LIMITS.fit_error < 0.05               # m/s^2


def test_track_length_and_direction():
    track = ellipse(100, 100)
    assert track.length == pytest.approx(2 * np.pi * 100, rel=1e-3)
    # Anticlockwise is positive. Smoothing by 1 cm moves curvature by about 3%.
    assert np.allclose(track.curvature, 0.01, rtol=0.05)


def test_circle_matches_the_hand_calculation():
    """On a constant circle, speed follows from v^2 / R = lateral limit."""
    track = ellipse(100, 100)
    lap = fastest_lap(track, LIMITS, follow_centre=True)
    v = 30.0
    for _ in range(100):
        v = (100 * float(LIMITS("lateral", v))) ** 0.5
    assert lap.time == pytest.approx(track.length / v, rel=0.01)


def test_racing_line_beats_the_middle_of_the_road(oval):
    track, lap = oval
    assert lap.time < fastest_lap(track, LIMITS, follow_centre=True).time


def test_car_stays_on_the_track(oval):
    track, lap = oval
    half = CAR_WIDTH / 2
    assert np.all(lap.n <= track.left - half + 1e-5)
    assert np.all(-lap.n <= track.right - half + 1e-5)


def test_independent_method_agrees(oval):
    track, lap = oval
    assert speed_check(track, lap, LIMITS) == pytest.approx(lap.time, rel=0.01)


def test_less_grip_is_slower(oval):
    track, lap = oval
    slippery = Limits(Car(mu0=0.85 * Car().mu0))
    assert fastest_lap(track, slippery).time > lap.time
