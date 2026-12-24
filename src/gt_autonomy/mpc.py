"""Step 4a: a driver that looks ahead.

Twenty times a second this model predictive controller (MPC) predicts the next
two seconds, picks the best steering and pedals, applies the first moment of
that plan, and then plans again.

It drives the four-wheel car from Step 2 but thinks with a simpler two-axle
model, so it always works with an imperfect picture of the car, as a real
controller does.

Run:  python -m gt_autonomy.mpc
"""
from dataclasses import dataclass
from math import cos, sin
from time import perf_counter

import casadi as ca
import numpy as np

from gt_autonomy.grip import G, RHO, Car
from gt_autonomy.raceline import CAR_WIDTH, Limits, clock, fastest_lap
from gt_autonomy.track import load
from gt_autonomy.vehicle import Chassis, State, step

DT = 0.05                        # time between decisions, s
HORIZON = 40                     # decisions planned ahead: 2 seconds
FORCE = 1e4                      # forces are handled in units of 10 kN
STEER_RATE = 1.0                 # fastest steering movement, rad/s
FORCE_RATE = 25.0                # fastest pedal movement, x 10 kN/s
SLIP_LIMIT = 0.11                # tyre slip angle just below peak grip, rad

# Planned state: offset, heading error, vx, vy, yaw rate, steer, force.
# Planned input: steer rate, force rate, and two emergency allowances (leaving
# the track, over-slipping the tyres) that are heavily charged.
NX, NU, NP = 7, 4, 5


def axle_grip(car, load, moved):
    """Total peak force of an axle carrying load, with moved N shifted across."""
    k = car.load_sens
    return car.mu0 * ((1 + k) * load - k / car.fz0 * (load ** 2 / 2 + 2 * moved ** 2))


def two_axle_model(car, ch):
    """CasADi function: state rates, slip angles and grip use."""
    x, u, kc = ca.MX.sym("x", NX), ca.MX.sym("u", NU), ca.MX.sym("kc")
    n, xi, vx, vy, r, steer, f = ca.vertsplit(x)
    lf = car.wheelbase * (1 - car.front_weight)
    lr = car.wheelbase - lf
    force = f * FORCE
    braking = (force - ca.sqrt(force ** 2 + 200.0 ** 2)) / 2      # smooth min(f, 0)
    fx_f = ch.brake_front * braking
    fx_r = force - fx_f

    down = 0.5 * RHO * car.ClA * vx ** 2
    drag = 0.5 * RHO * car.CdA * vx ** 2 + car.roll_res * (car.m * G + down)
    shift = (force - drag) * car.h_cg / car.wheelbase
    load_f = car.m * G * car.front_weight + down * car.front_aero - shift
    load_r = car.m * G * (1 - car.front_weight) + down * (1 - car.front_aero) + shift
    across = car.m * vx * r * car.h_cg / car.track
    peak_f = axle_grip(car, load_f, across * car.front_roll)
    peak_r = axle_grip(car, load_r, across * (1 - car.front_roll))

    def lateral(slip, peak, fx):
        z = car.B * slip
        curve = ca.sin(car.C * ca.atan(z - car.E * (z - ca.atan(z))))
        return peak * curve * ca.sqrt(ca.fmax(1 - (fx / peak) ** 2, 0.04))
    slip_f = steer - ca.atan((vy + lf * r) / vx)
    slip_r = -ca.atan((vy - lr * r) / vx)
    fy_f, fy_r = lateral(slip_f, peak_f, fx_f), lateral(slip_r, peak_r, fx_r)

    progress = (vx * ca.cos(xi) - vy * ca.sin(xi)) / (1 - n * kc)
    rates = ca.vertcat(
        vx * ca.sin(xi) + vy * ca.cos(xi),
        r - kc * progress,
        (fx_r + fx_f * ca.cos(steer) - fy_f * ca.sin(steer) - drag) / car.m + r * vy,
        (fy_r + fy_f * ca.cos(steer) + fx_f * ca.sin(steer)) / car.m - r * vx,
        (lf * (fy_f * ca.cos(steer) + fx_f * ca.sin(steer)) - lr * fy_r) / ch.Izz,
        u[0], u[1])
    use = ca.vertcat(slip_f, slip_r, fx_f / peak_f, fx_r / peak_r)
    return ca.Function("model", [x, u, kc], [rates, progress, use])


class Driver:
    def __init__(self, car, ch, track, plan):
        self.car, self.ch, self.track, self.plan = car, ch, track, plan
        self.model = two_axle_model(car, ch)
        self.guess = None
        self._build()

    def _build(self):
        x, u, p = ca.MX.sym("x", NX), ca.MX.sym("u", NU), ca.MX.sym("p", NP)
        kc, n_ref, v_ref, low, high = ca.vertsplit(p)

        def f(a):
            return self.model(a, u, kc)[0]
        h, a = DT / 2, x
        for _ in range(2):
            k1 = f(a)
            k2 = f(a + h / 2 * k1)
            k3 = f(a + h / 2 * k2)
            k4 = f(a + h * k3)
            a = a + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        nxt = ca.Function("next", [x, u, p], [a])

        use = self.model(x, u, kc)[2]
        top = self.car.power * self.car.driveline_eff / FORCE
        rules = ca.Function("rules", [x, u, p], [ca.vertcat(
            x[0] - high - u[2], low - x[0] - u[2],
            use[0] - SLIP_LIMIT - u[3], -use[0] - SLIP_LIMIT - u[3],
            use[1] - SLIP_LIMIT - u[3], -use[1] - SLIP_LIMIT - u[3],
            use[2] ** 2 - 0.9, use[3] ** 2 - 0.9,
            (x[6] * x[2] - top) / 10)])
        cost = ca.Function("cost", [x, u, p], [
            0.3 * (x[0] - n_ref) ** 2 + 0.15 * (x[2] - v_ref) ** 2
            + 2.0 * x[1] ** 2 + 5.0 * x[3] ** 2 / 100
            + 2.0 * u[0] ** 2 + 0.002 * u[1] ** 2
            + 200 * u[2] ** 2 + 20 * u[2] + 5000 * u[3] ** 2 + 50 * u[3]])

        # Stage-by-stage ordering lets the solver exploit the time structure
        start, par = ca.MX.sym("start", NX), ca.MX.sym("par", NP, HORIZON + 1)
        w, g, equal, total = [], [], [], 0
        lbw, ubw, lbg, ubg = [], [], [], []
        x_low = [-20, -0.8, 5, -15, -3, -self.ch.max_steer, -self.ch.max_brake / FORCE]
        x_high = [20, 0.8, 95, 15, 3, self.ch.max_steer, 4]
        xs = [ca.MX.sym(f"x{k}", NX) for k in range(HORIZON + 1)]
        us = [ca.MX.sym(f"u{k}", NU) for k in range(HORIZON)]
        for k in range(HORIZON + 1):
            w.append(xs[k])
            lbw += [-np.inf] * NX if k == 0 else x_low
            ubw += [np.inf] * NX if k == 0 else x_high
            if k == HORIZON:
                total += 3 * cost(xs[k], ca.DM.zeros(NU), par[:, k])
                break
            w.append(us[k])
            lbw += [-STEER_RATE, -FORCE_RATE, 0, 0]
            ubw += [STEER_RATE, FORCE_RATE, 10, 1]
            total += cost(xs[k], us[k], par[:, k])
            g.append(xs[k + 1] - nxt(xs[k], us[k], par[:, k]))
            lbg += [0] * NX
            ubg += [0] * NX
            equal += [True] * NX
            if k == 0:
                g.append(xs[0] - start)
                lbg += [0] * NX
                ubg += [0] * NX
                equal += [True] * NX
            else:                                # stage 0 is already fixed
                g.append(rules(xs[k], us[k], par[:, k]))
                lbg += [-np.inf] * 9
                ubg += [0] * 9
                equal += [False] * 9
        nlp = {"x": ca.vertcat(*w), "f": total, "g": ca.vertcat(*g),
               "p": ca.vertcat(start, ca.vec(par))}
        self.solver = ca.nlpsol("mpc", "fatrop", nlp, {
            "structure_detection": "auto", "equality": equal, "expand": True,
            "print_time": False, "fatrop": {"print_level": 0, "max_iter": 60,
                                            "tol": 1e-4, "mu_init": 1e-2}})
        self.box = dict(lbx=lbw, ubx=ubw, lbg=lbg, ubg=ubg)

    def look_up(self, s):
        """Track and plan at distances s: curvature, offset, speed, edges."""
        t, half = self.track, CAR_WIDTH / 2
        return np.array([np.interp(s, t.s, a, period=t.length) for a in (
            t.curvature, self.plan.n, self.plan.v, -(t.right - half), t.left - half)])

    def decide(self, s, x):
        """Return (steer rate, force rate, solver succeeded)."""
        if self.guess is None:
            v = self.look_up(np.array([s]))[2, 0]
            self.path = s + v * DT * np.arange(HORIZON + 1)
            ref = self.look_up(self.path)
            xs = np.tile(x[:, None], HORIZON + 1)
            xs[0], xs[2] = ref[1], ref[2]
            us = np.zeros((NU, HORIZON))
        else:                                    # last plan, moved on one step
            xs, us = self.guess
            xs = np.hstack([xs[:, 1:], xs[:, -1:]])
            us = np.hstack([us[:, 1:], us[:, -1:]])
            self.path = np.append(self.path[1:], 2 * self.path[-1] - self.path[-2])
            self.path += s - self.path[0]
        xs[:, 0] = x
        ref = self.look_up(self.path)
        first = np.vstack([xs[:, :-1], us]).T.ravel()
        sol = self.solver(x0=np.append(first, xs[:, -1]),
                          p=np.append(x, ref.T.ravel()), **self.box)
        ok = bool(self.solver.stats()["success"])
        w = np.array(sol["x"]).ravel()
        table = w[:-NX].reshape(HORIZON, NX + NU).T
        if ok or np.all(np.isfinite(w)):
            xs = np.hstack([table[:NX], w[-NX:, None]])
            us = table[NX:]
        self.guess = xs, us
        ref_k = ref[0]
        speed = ((xs[2] * np.cos(xs[1]) - xs[3] * np.sin(xs[1])) / (1 - xs[0] * ref_k))
        self.path = s + np.append(0, np.cumsum(DT * (speed[1:] + speed[:-1]) / 2))
        return us[0, 0], us[1, 0], ok


def locate(track, x, y, near):
    """Distance along the centre line and offset from it, searching near a guess."""
    N = len(track.x)
    i0 = int(near / track.ds)
    best = None
    for i in range(i0 - 3, i0 + 6):
        a, b = i % N, (i + 1) % N
        dx, dy = track.x[b] - track.x[a], track.y[b] - track.y[a]
        size = dx * dx + dy * dy
        along = min(1.0, max(0.0, ((x - track.x[a]) * dx + (y - track.y[a]) * dy) / size))
        ex, ey = x - track.x[a] - along * dx, y - track.y[a] - along * dy
        gap = ex * ex + ey * ey
        if best is None or gap < best[0]:
            turn = (track.heading[b] - track.heading[a] + np.pi) % (2 * np.pi) - np.pi
            best = (gap, (i + along) * track.ds, (dx * ey - dy * ex) / size ** 0.5,
                    track.heading[a] + along * turn)
    return best[1:]


@dataclass
class Drive:
    log: np.ndarray              # t, s, x, y, n, vx, vy, yaw rate, steer, force
    lap_time: float              # nan if the lap was not finished
    off_track: float             # worst distance of a car side past the edge, m
    solve_ms: np.ndarray
    failures: int


def drive_lap(car, ch, track, plan, model_car=None, seconds=200.0, sim_dt=0.0025):
    """Flying lap: start on the plan at the line and drive until back there.

    model_car is what the controller believes the car to be; default: the truth.
    """
    driver = Driver(model_car or car, ch, track, plan)
    x, y = track.offset(plan.n)
    slope = np.arctan2(plan.n[1] - plan.n[-1], 2 * track.ds)
    now = State(x=float(x[0]), y=float(y[0]), yaw=float(track.heading[0] + slope),
                vx=float(plan.v[0]), ax=float(plan.ax[0]))
    s, steer, force = 0.0, 0.0, 0.3
    rows, times, failures, off, lap_time = [], [], 0, -9.0, float("nan")
    for i in range(round(seconds / DT)):
        s_new, n, heading = locate(track, now.x, now.y, s)
        if s_new >= track.length:
            part = (track.length - s) / (s_new - s)
            lap_time = (i - 1 + part) * DT
            break
        s = s_new
        left, right = (np.interp(s, track.s, e, period=track.length)
                       for e in (track.left, track.right))
        reach = CAR_WIDTH / 2
        off = max(off, n + reach - left, -n + reach - right)
        if off > 3.0 or now.vx < 5.0:            # crashed
            break
        xi = (now.yaw - heading + np.pi) % (2 * np.pi) - np.pi
        rows.append((i * DT, s, now.x, now.y, n, now.vx, now.vy, now.r, steer,
                     force * FORCE))
        begin = perf_counter()
        steer_rate, force_rate, ok = driver.decide(
            s, np.array([n, xi, now.vx, now.vy, now.r, steer, force]))
        times.append(1000 * (perf_counter() - begin))
        failures += not ok
        for _ in range(round(DT / sim_dt)):
            steer += steer_rate * sim_dt
            force += force_rate * sim_dt
            f = force * FORCE
            throttle = min(1.0, max(0.0, f) * max(now.vx, 5.0)
                           / (car.power * car.driveline_eff))
            now = step(car, ch, now, steer, throttle,
                       min(1.0, max(0.0, -f) / ch.max_brake), sim_dt)
    return Drive(np.array(rows), lap_time, off, np.array(times), failures)


def report(name, plan, run):
    result = clock(run.lap_time) if run.lap_time == run.lap_time else (
        f"stopped at {run.log[-1, 1]:.0f} m")
    side = (f"{-run.off_track:.2f} m inside the edge" if run.off_track <= 0
            else f"{run.off_track:.2f} m OVER the edge")
    print(f"  {name}: plan {clock(plan.time)}, driven {result}, closest {side}, "
          f"solve median {np.median(run.solve_ms):.0f} ms, "
          f"worst {run.solve_ms.max():.0f} ms, failed solves {run.failures}")


def make_plan(car, ch, track, grip_use, edge=0.3):
    """A racing line this car can really follow: true brake balance, some room."""
    return fastest_lap(track, Limits(car, grip_use, ch.brake_front), edge=edge)


if __name__ == "__main__":
    car, ch, track = Car(), Chassis(), load("Silverstone")
    print("Silverstone, driven by the MPC in the four-wheel car")
    for use in (0.85, 0.90, 0.95):
        plan = make_plan(car, ch, track, use)
        report(f"{use:.0%} of grip", plan, drive_lap(car, ch, track, plan))
