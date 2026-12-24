"""Step 3b: the fastest possible lap.

Chooses the path and the speed together, as one optimal control problem.
The car is a point that must stay inside the Step 1 grip limits, which grow
with speed because of downforce. Solved with CasADi and IPOPT.

Run:  python -m gt_autonomy.raceline
"""
from dataclasses import dataclass, replace

import casadi as ca
import numpy as np

from gt_autonomy.grip import (Car, axle_loads, max_accel, max_braking, max_lateral,
                              resistance, solve, tyre_peak)
from gt_autonomy.track import Track, load

CAR_WIDTH = 2.0


def fixed_balance_braking(car, v, front):
    """Peak deceleration when a set share of braking goes to the front axle.

    The limit comes when either axle runs out of grip, so it is lower than
    Step 1's max_braking, which assumes a perfect split at every speed.
    """
    def ok(a):
        total = car.m * a - resistance(car, v)
        load_f, load_r = axle_loads(car, v, -a)
        return (front * total <= 2 * tyre_peak(car, load_f / 2)
                and (1 - front) * total <= 2 * tyre_peak(car, load_r / 2))
    return solve(ok)


class Limits:
    """Step 1 grip limits as smooth functions of speed, in m/s^2.

    grip_use below 1 keeps some grip in reserve. brake_front is the car's
    fixed front brake share; None assumes a perfect split.
    """
    def __init__(self, car, grip_use=1.0, brake_front=None):
        self.car, self.grip_use = car, grip_use
        self.power = car.power * car.driveline_eff / car.m
        v = np.linspace(8, 95, 40)
        drag = np.array([resistance(car, a) / car.m for a in v])
        endless = replace(car, power=1e9)        # leaves only the traction limit
        fits = {
            "lateral": [max_lateral(car, a)[0] for a in v],
            "brake": np.array([max_braking(car, a) if brake_front is None else
                               fixed_balance_braking(car, a, brake_front)
                               for a in v]) - drag,
            "drive": np.array([max_accel(endless, a) for a in v]) + drag,
            "drag": drag,
        }
        self.coef = {k: np.polyfit(v ** 2 / 1e4, y, 3) for k, y in fits.items()}
        self.fit_error = max(
            np.max(np.abs(np.polyval(self.coef[k], v ** 2 / 1e4) - y))
            for k, y in fits.items())

    def __call__(self, name, v):
        z, out = v * v / 1e4, 0.0
        for c in self.coef[name]:
            out = out * z + float(c)
        return out if name == "drag" else out * self.grip_use


@dataclass(frozen=True)
class Lap:
    time: float
    n: np.ndarray                # offset left of the centre line, m
    v: np.ndarray                # speed, m/s
    curvature: np.ndarray        # of the driven path, 1/m
    ax: np.ndarray               # change of speed, m/s^2
    t: np.ndarray                # time at each point, s


def fastest_lap(track: Track, limits: Limits, follow_centre=False, edge=0.0,
                verbose=False):
    """Minimum-time lap, keeping the car at least edge metres inside the track.

    follow_centre locks the car to the middle of the road.
    """
    N, ds = len(track.x), track.ds
    kc = ca.DM(track.curvature)
    opti = ca.Opti()
    n, xi, v = opti.variable(N), opti.variable(N), opti.variable(N)
    k100 = opti.variable(N)                      # path curvature x 100
    drive, brake = opti.variable(N), opti.variable(N)
    k = k100 / 100

    stretch = (1 - n * kc) / ca.cos(xi)          # path metres per centre metre
    pace = stretch / v                           # seconds per centre metre
    ax = drive - brake - limits("drag", v)
    nxt = list(range(1, N)) + [0]                # the lap joins up with itself

    def join(state, rate):
        opti.subject_to(state[nxt] - state == ds / 2 * (rate[nxt] + rate))
    join(n, (1 - n * kc) * ca.tan(xi))
    join(xi, k * stretch - kc)
    join(v, ax * pace)

    # Tyres share their grip between speeding up or slowing down and turning
    along = drive / limits("drive", v) + brake / limits("brake", v)
    across = v ** 2 * k / limits("lateral", v)
    opti.subject_to(along ** 2 + across ** 2 <= 1)
    opti.subject_to(drive * v / limits.power <= 1)
    opti.subject_to(opti.bounded(0, drive, 40))
    opti.subject_to(opti.bounded(0, brake, 60))
    opti.subject_to(opti.bounded(8, v, 95))
    opti.subject_to(opti.bounded(-0.5, xi, 0.5))
    if follow_centre:
        opti.subject_to(n == 0)
    else:
        half = CAR_WIDTH / 2 + edge
        opti.subject_to(opti.bounded(-(track.right - half), n, track.left - half))

    # A tiny charge for sudden inputs removes chatter; it is not lap time
    lap_time = ds * ca.sum1(pace)
    rough = (ca.sumsqr(k100[nxt] - k100) * 0.05
             + ca.sumsqr(drive[nxt] - drive) * 1e-5
             + ca.sumsqr(brake[nxt] - brake) * 1e-5)
    opti.minimize(lap_time + rough)
    opti.set_initial(v, 35)
    opti.set_initial(k100, 100 * track.curvature)
    opti.set_initial(drive, 3)
    opti.set_initial(brake, 0.5)
    opti.solver("ipopt", {"print_time": False},
                {"print_level": 5 if verbose else 0, "sb": "yes", "max_iter": 800})
    sol = opti.solve()
    pace_s = np.array(sol.value(pace))
    t = np.append(0, np.cumsum(ds * (pace_s + np.roll(pace_s, -1)) / 2))[:-1]
    return Lap(float(sol.value(lap_time)), *(np.array(sol.value(a)) for a in (n, v, k, ax)), t)


def speed_check(track, lap, limits):
    """Independent lap time for the same line, by forward and backward passes.

    Shares only the grip limits with the optimiser, so agreement means the
    optimiser's speeds are right.
    """
    x, y = track.offset(lap.n)
    step = np.hypot(np.roll(x, -1) - x, np.roll(y, -1) - y)
    k = np.abs(lap.curvature)
    grid = np.linspace(8, 95, 4000)
    corner = grid ** 2 * k[:, None] <= limits("lateral", grid)
    v = grid[np.maximum(corner.cumprod(axis=1).sum(axis=1) - 1, 0)]
    N = len(v)

    def spare(speed, curv):
        used = min(speed ** 2 * curv / limits("lateral", speed), 1.0)
        return (1 - used ** 2) ** 0.5
    for i in range(2 * N):                       # two laps, so the ends join up
        a, b = i % N, (i + 1) % N
        push = min(limits("drive", v[a]) * spare(v[a], k[a]), limits.power / v[a])
        acc = push - limits("drag", v[a])
        v[b] = min(v[b], max(v[a] ** 2 + 2 * acc * step[a], 64.0) ** 0.5)
    for i in range(2 * N, 0, -1):
        a, b = i % N, (i - 1) % N
        dec = limits("brake", v[a]) * spare(v[a], k[a]) + limits("drag", v[a])
        v[b] = min(v[b], (v[a] ** 2 + 2 * dec * step[b]) ** 0.5)
    return float(np.sum(step * 2 / (v + np.roll(v, -1))))


def clock(seconds):
    return f"{int(seconds // 60)}:{seconds % 60:06.3f}"


if __name__ == "__main__":
    track = load("Silverstone")
    print(f"Silverstone: {track.length:.0f} m, {len(track.x)} points")
    full = Limits(Car())
    centre = fastest_lap(track, full, follow_centre=True)
    best = fastest_lap(track, full)
    careful = fastest_lap(track, Limits(Car(), grip_use=0.95))
    wet = fastest_lap(track, Limits(Car(mu0=0.85 * Car().mu0)))
    print(f"  Middle of the road:       {clock(centre.time)}")
    print(f"  Fastest line:             {clock(best.time)}"
          f"  (independent check {clock(speed_check(track, best, full))})")
    print(f"  Keeping 5% grip spare:    {clock(careful.time)}")
    print(f"  With 15% less tyre grip:  {clock(wet.time)}")
    print(f"  Speed range: {best.v.min() * 3.6:.0f} to {best.v.max() * 3.6:.0f} km/h")
