"""Step 1: how much grip does a GT car have at each speed?

Four-wheel, steady-state model: Pacejka-style tyre with load sensitivity,
weight transfer and downforce. Parameters are REPRESENTATIVE of a GT3-type
car, not measured from a real one. We replace them when we validate.

Run:  python -m gt_autonomy.grip
SI units throughout: m, kg, s, N, rad, W.
"""
from dataclasses import dataclass, replace
from math import atan, sin

G = 9.81
RHO = 1.20  # air density, kg/m^3


@dataclass(frozen=True)
class Car:
    m: float = 1350.0            # mass with driver
    wheelbase: float = 2.65
    track: float = 1.65
    h_cg: float = 0.45           # centre of gravity height
    front_weight: float = 0.46   # static weight share on front axle
    front_roll: float = 0.50     # share of lateral load transfer taken by front
    ClA: float = 3.2             # downforce coefficient x area
    CdA: float = 1.1             # drag coefficient x area
    front_aero: float = 0.43     # downforce share on front axle
    power: float = 400e3         # engine power
    driveline_eff: float = 0.92
    roll_res: float = 0.015
    # Tyre
    mu0: float = 1.60            # peak friction at reference load
    fz0: float = 3500.0          # reference load
    load_sens: float = 0.10      # friction lost per +100% of reference load
    B: float = 12.0
    C: float = 1.5
    E: float = -0.5


def tyre_peak(car, fz):
    """Largest force one tyre can make at vertical load fz."""
    fz = max(fz, 0.0)
    return car.mu0 * (1 - car.load_sens * (fz / car.fz0 - 1)) * fz


def tyre_fy(car, alpha, fz):
    """Magic Formula lateral force at slip angle alpha."""
    x = car.B * alpha
    return tyre_peak(car, fz) * sin(car.C * atan(x - car.E * (x - atan(x))))


def axle_loads(car, v, ax=0.0):
    """Front and rear axle vertical load. ax > 0 is acceleration."""
    down = 0.5 * RHO * car.ClA * v * v
    shift = car.m * ax * car.h_cg / car.wheelbase
    w = car.m * G
    return (w * car.front_weight + down * car.front_aero - shift,
            w * (1 - car.front_weight) + down * (1 - car.front_aero) + shift)


def wheel_loads(car, v, ay):
    """((front inner, outer), (rear inner, outer)) in a steady corner."""
    total = car.m * ay * car.h_cg / car.track
    out = []
    for fz, share in zip(axle_loads(car, v), (car.front_roll, 1 - car.front_roll)):
        d = min(total * share, fz / 2)  # an inside wheel cannot go below zero
        out.append((fz / 2 - d, fz / 2 + d))
    return tuple(out)


def solve(ok, lo=0.0, hi=60.0):
    """Largest x for which ok(x) holds, by bisection."""
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo


def max_lateral(car, v):
    """(max lateral acceleration, axle that gives up first)."""
    def margins(ay):
        front, rear = wheel_loads(car, v, ay)
        need_f = car.m * ay * car.front_weight
        need_r = car.m * ay * (1 - car.front_weight)
        return (sum(tyre_peak(car, f) for f in front) - need_f,
                sum(tyre_peak(car, f) for f in rear) - need_r)
    ay = solve(lambda a: min(margins(a)) >= 0)
    mf, mr = margins(ay + 1e-3)
    return ay, "front" if mf < mr else "rear"


def resistance(car, v):
    return 0.5 * RHO * car.CdA * v * v + car.roll_res * sum(axle_loads(car, v))


def max_braking(car, v):
    """Peak deceleration with ideal brake balance."""
    def ok(a):
        grip = sum(2 * tyre_peak(car, fz / 2) for fz in axle_loads(car, v, -a))
        return grip + resistance(car, v) >= car.m * a
    return solve(ok)


def max_accel(car, v):
    """Rear-wheel drive: limited by traction or by power."""
    engine = car.power * car.driveline_eff / max(v, 1.0)
    def ok(a):
        grip = 2 * tyre_peak(car, axle_loads(car, v, a)[1] / 2)
        return min(grip, engine) - resistance(car, v) >= car.m * a
    return solve(ok)


def top_speed(car):
    return solve(lambda v: car.power * car.driveline_eff
                 >= resistance(car, v) * v, 1.0, 150.0)


def self_checks(car):
    # Wheel loads must add up to weight plus downforce
    v, ay = 50.0, 12.0
    total = sum(sum(axle) for axle in wheel_loads(car, v, ay))
    assert abs(total - (car.m * G + 0.5 * RHO * car.ClA * v * v)) < 1e-6
    # Hand-checkable case: no aero, no load sensitivity, so limit = mu * g
    simple = replace(car, ClA=0.0, load_sens=0.0)
    assert abs(max_lateral(simple, 30.0)[0] - simple.mu0 * G) < 1e-3
    # The tyre curve must actually reach its stated peak, and be symmetric
    curve = [tyre_fy(car, i / 1000, 3500) for i in range(400)]
    assert abs(max(curve) / tyre_peak(car, 3500) - 1) < 1e-3
    assert abs(tyre_fy(car, 0.05, 3500) + tyre_fy(car, -0.05, 3500)) < 1e-9
    # Load transfer must cost grip; downforce must add it
    assert max_lateral(replace(car, h_cg=0.0), 30)[0] > max_lateral(car, 30)[0]
    assert max_lateral(car, 70)[0] > max_lateral(car, 20)[0]


if __name__ == "__main__":
    car = Car()
    self_checks(car)
    print("All self-checks passed\n")
    print("km/h  corner g  brake g  accel g  gives up first")
    for kmh in (50, 100, 150, 200, 250):
        v = kmh / 3.6
        ay, axle = max_lateral(car, v)
        print(f"{kmh:4d}  {ay/G:8.2f}  {max_braking(car, v)/G:7.2f}"
              f"  {max_accel(car, v)/G:7.2f}  {axle}")
    print(f"\nTop speed: {top_speed(car)*3.6:.0f} km/h")
    wet = replace(car, mu0=car.mu0 * 0.85)
    print(f"Corner g at 150 km/h with 15% less grip: "
          f"{max_lateral(wet, 150/3.6)[0]/G:.2f}")
