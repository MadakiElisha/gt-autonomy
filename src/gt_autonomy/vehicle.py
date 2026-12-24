"""Step 2: a car that moves, slides and spins.

Four-wheel dynamic model using the Step 1 tyres. Axes: x forward, y left,
yaw anticlockwise, so positive steer turns left.

What it leaves out for now: wheel spin (drive and brake act as forces that
the tyre caps at its grip limit), suspension motion, and tyre temperature.

Run:  python -m gt_autonomy.vehicle
"""
from dataclasses import dataclass
from math import atan2, cos, hypot, sin, sqrt

from gt_autonomy.grip import G, RHO, Car, axle_loads, max_lateral, tyre_fy, tyre_peak


@dataclass(frozen=True)
class Chassis:
    Izz: float = 2000.0          # yaw inertia, kg m^2
    brake_front: float = 0.60    # share of braking on the front axle
    max_brake: float = 45e3      # total brake force at full pedal, N
    max_steer: float = 0.40      # road-wheel angle, rad
    load_lag: float = 0.10       # time for weight transfer to build, s


@dataclass(frozen=True)
class State:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    vx: float = 0.0              # forward speed in the car's frame
    vy: float = 0.0              # sideways speed in the car's frame
    r: float = 0.0               # yaw rate
    ax: float = 0.0              # lagged accelerations that shift the load
    ay: float = 0.0

    @property
    def speed(self):
        return hypot(self.vx, self.vy)

    @property
    def sideslip(self):
        """Angle between where the car points and where it is going."""
        return atan2(self.vy, max(self.vx, 0.1))


def wheel_forces(car, ch, s, steer, throttle, brake):
    """[(x position, y position, fx, fy, load)] in the car's frame: FL FR RL RR."""
    steer = max(-ch.max_steer, min(ch.max_steer, steer))
    engine = throttle * car.power * car.driveline_eff / max(s.vx, 5.0)
    braking = brake * ch.max_brake if s.vx > 0.5 else 0.0
    cg_to_front = car.wheelbase * (1 - car.front_weight)
    front, rear = axle_loads(car, max(s.vx, 0.0), s.ax)
    shift = car.m * s.ay * car.h_cg / car.track
    axles = (
        (cg_to_front, front, shift * car.front_roll, steer,
         -braking * ch.brake_front),
        (cg_to_front - car.wheelbase, rear, shift * (1 - car.front_roll), 0.0,
         engine - braking * (1 - ch.brake_front)),
    )
    wheels = []
    for px, load, moved, angle, axle_fx in axles:
        load = max(load, 0.0)
        moved = max(-load / 2, min(load / 2, moved))
        for side in (1, -1):     # left, then right; a left turn loads the right
            fz = load / 2 - side * moved
            py = side * car.track / 2
            u, w = s.vx - s.r * py, s.vy + s.r * px
            slip = angle - atan2(w, max(u, 1.0))
            peak = tyre_peak(car, fz)
            f_long = max(-0.98 * peak, min(0.98 * peak, axle_fx / 2))
            # Friction ellipse: grip used to drive or brake is lost to cornering
            left = sqrt(1 - (f_long / peak) ** 2) if peak > 0 else 0.0
            f_lat = tyre_fy(car, slip, fz) * left
            wheels.append((px, py,
                           f_long * cos(angle) - f_lat * sin(angle),
                           f_long * sin(angle) + f_lat * cos(angle), fz))
    return wheels


def derivative(car, ch, s, steer, throttle, brake):
    wheels = wheel_forces(car, ch, s, steer, throttle, brake)
    total_load = sum(w[4] for w in wheels)
    drag = 0.5 * RHO * car.CdA * s.speed * s.vx
    rolling = car.roll_res * total_load * min(max(s.vx, 0.0), 1.0)
    ax = (sum(w[2] for w in wheels) - drag - rolling) / car.m
    ay = sum(w[3] for w in wheels) / car.m
    yaw_moment = sum(px * fy - py * fx for px, py, fx, fy, _ in wheels)
    return (s.vx * cos(s.yaw) - s.vy * sin(s.yaw),
            s.vx * sin(s.yaw) + s.vy * cos(s.yaw),
            s.r,
            ax + s.r * s.vy,
            ay - s.r * s.vx,
            yaw_moment / ch.Izz,
            (ax - s.ax) / ch.load_lag,
            (ay - s.ay) / ch.load_lag)


def step(car, ch, s, steer=0.0, throttle=0.0, brake=0.0, dt=0.002):
    """Advance one time step with fourth-order Runge-Kutta."""
    v0 = (s.x, s.y, s.yaw, s.vx, s.vy, s.r, s.ax, s.ay)

    def f(k, h):
        moved = State(*(a + h * b for a, b in zip(v0, k)))
        return derivative(car, ch, moved, steer, throttle, brake)
    k1 = f((0.0,) * 8, 0.0)
    k2 = f(k1, dt / 2)
    k3 = f(k2, dt / 2)
    k4 = f(k3, dt)
    return State(*(a + dt / 6 * (p + 2 * q + 2 * u + w)
                   for a, p, q, u, w in zip(v0, k1, k2, k3, k4)))


def simulate(car, ch, s, driver, seconds, dt=0.002):
    """driver(t, state) returns (steer, throttle, brake). Returns [(t, state)]."""
    log = [(0.0, s)]
    for i in range(round(seconds / dt)):
        s = step(car, ch, s, *driver(i * dt, s), dt)
        log.append(((i + 1) * dt, s))
    return log


def hold_speed(target):
    """Throttle and brake that keep the car near a speed."""
    def pedals(s):
        error = target - s.speed
        return max(0.0, min(1.0, 0.15 + 0.5 * error)), max(0.0, min(1.0, -0.2 * error))
    return pedals


def cornering_limit(car, ch, v, seconds=12.0):
    """Turn the wheel slowly at constant speed; return peak lateral g."""
    pedals = hold_speed(v)
    log = simulate(car, ch, State(vx=v),
                   lambda t, s: (0.012 * t, *pedals(s)), seconds)
    return max(s.ay for _, s in log) / G


def power_slide(car, ch, throttle, countersteer=0.0, v=60 / 3.6, seconds=5.0):
    """Settle into a left corner, then press the throttle at t = 2 s.

    countersteer is radians of steering per radian of slide angle; 0 means
    the driver holds the wheel still.
    """
    pedals = hold_speed(v)

    def driver(t, s):
        if t < 2.0:
            return (0.09, *pedals(s))
        return (0.09 + countersteer * s.sideslip, throttle, 0.0)
    return simulate(car, ch, State(vx=v), driver, seconds)


if __name__ == "__main__":
    car, ch = Car(), Chassis()
    print("Cornering limit: moving car against the Step 1 prediction")
    for kmh in (100, 150, 200):
        v = kmh / 3.6
        print(f"  {kmh} km/h: {cornering_limit(car, ch, v):.2f} g"
              f"  (Step 1: {max_lateral(car, v)[0] / G:.2f} g)")
    stop = simulate(car, ch, State(vx=200 / 3.6), lambda t, s: (0, 0, 1), 6.0)
    t, s = next((t, s) for t, s in stop if s.vx < 1.0)
    print(f"Full braking from 200 km/h: {s.x:.0f} m in {t:.1f} s")
    print("Throttle in a 60 km/h corner, steering held still")
    for throttle in (0.2, 0.5, 1.0):
        worst = max(abs(s.sideslip) for _, s in power_slide(car, ch, throttle))
        print(f"  {throttle:4.0%} throttle: largest slide angle "
              f"{worst * 57.3:3.0f} deg{'  -> SPIN' if worst > 1.0 else ''}")
    worst = max(abs(s.sideslip) for _, s in power_slide(car, ch, 0.5, countersteer=1.0))
    print(f"   50% throttle with countersteer: {worst * 57.3:.0f} deg  -> caught")
