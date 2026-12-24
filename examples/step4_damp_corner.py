"""One fast Silverstone corner, twice on a damp track: grip unknown, grip known."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gt_autonomy.grip import Car
from gt_autonomy.mpc import drive_lap, make_plan
from gt_autonomy.track import load
from gt_autonomy.vehicle import Chassis

INK, MUTED = "#191919", "#666666"
dry, damp = Car(), Car(mu0=0.85 * Car().mu0)
ch, track = Chassis(), load("Silverstone")
bold = make_plan(dry, ch, track, 0.90)
wary = make_plan(damp, ch, track, 0.85)
RUNS = [("Driver knows the grip is low", damp, damp, wary, "#257de0"),
        ("Driver expects a dry track", damp, dry, bold, "#f47230")]

fig, ax = plt.subplots(figsize=(7, 5.6), dpi=170)
show = (track.s > 290) & (track.s < 560)
lx, ly = track.offset(track.left)
rx, ry = track.offset(-track.right)
ax.fill(np.r_[lx[show], rx[show][::-1]], np.r_[ly[show], ry[show][::-1]],
        color="#efefef", lw=0)
for ex, ey in ((lx, ly), (rx, ry)):
    ax.plot(ex[show], ey[show], color="#8a8a8a", lw=1)
for name, car, belief, plan, color in RUNS:
    run = drive_lap(car, ch, track, plan, model_car=belief, seconds=10.0)
    log = run.log[(run.log[:, 1] > 290) & (run.log[:, 1] < 560)]
    ax.plot(log[:, 2], log[:, 3], color=color, lw=2.2, label=name)
    slowest = np.hypot(log[:, 5], log[:, 6]).min() * 3.6
    print(f"{name}: slowest {slowest:.0f} km/h, furthest past the edge "
          f"{max(run.off_track, 0):.2f} m")
    if run.off_track > 1:
        ax.plot(*log[-1, 2:4], "X", color=color, ms=13, mec="white", mew=1.5)
        ax.annotate("Leaves the track", log[-1, 2:4], xytext=(-6, -62),
                    textcoords="offset points", ha="center", color=INK, fontsize=10,
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.9))
ax.set_aspect("equal")
ax.axis("off")
ax.set_title("Same corner, 15% less grip: does the driver know?",
             loc="left", color=INK, fontsize=13, pad=14)
ax.legend(frameon=False, labelcolor=INK, loc="lower right")
x0, y0 = ax.get_xlim()[0], ax.get_ylim()[0]
ax.plot([x0, x0 + 50], [y0, y0], color=MUTED, lw=1.5)
ax.text(x0 + 25, y0 + 4, "50 m", ha="center", color=MUTED, fontsize=9)
out = Path(__file__).resolve().parents[1] / "output"
out.mkdir(exist_ok=True)
fig.savefig(out / "step4_damp_corner.png", bbox_inches="tight", facecolor="white")
print(f"Saved {out / 'step4_damp_corner.png'}")
