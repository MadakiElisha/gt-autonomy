"""Draw the same corner twice: hands still, and countersteering."""
from math import degrees
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.transforms import Affine2D

from gt_autonomy.grip import Car
from gt_autonomy.vehicle import Chassis, power_slide

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
RUNS = [("Countersteer: slide caught", 1.0, "#257de0"),
        ("Hands still: car spins", 0.0, "#f47230")]
LENGTH, WIDTH = 4.6, 2.0

fig, ax = plt.subplots(figsize=(7, 6.4), dpi=170)
for label, gain, color in RUNS:
    log = power_slide(Car(), Chassis(), 0.5, countersteer=gain)
    log = [(t, s) for t, s in log if t >= 0.8]
    ax.plot([s.x for _, s in log], [s.y for _, s in log],
            color=color, lw=2, label=label, zorder=2)
    for t, s in log[::200]:                       # one outline every 0.4 s
        if t < 2.0 and gain == 0.0:
            continue                              # both runs are identical so far
        box = Rectangle((-LENGTH / 2, -WIDTH / 2), LENGTH, WIDTH,
                        facecolor=color, edgecolor="white", lw=1.2, alpha=0.9, zorder=3)
        nose = Rectangle((LENGTH / 2 - 0.9, -WIDTH / 2), 0.9, WIDTH,
                         facecolor=INK, lw=0, zorder=4)
        for shape in (box, nose):
            shape.set_transform(Affine2D().rotate(s.yaw).translate(s.x, s.y)
                                + ax.transData)
            ax.add_patch(shape)
    worst = max(abs(s.sideslip) for _, s in log)
    print(f"{label}: largest slide angle {degrees(worst):.0f} deg")
    if gain == 1.0:
        start = next(s for t, s in log if t >= 2.0)

ax.annotate("50% throttle here", (start.x, start.y), xytext=(-14, 34),
            textcoords="offset points", ha="right", color=INK, fontsize=10,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=1), zorder=5)
ax.set_aspect("equal", adjustable="datalim")
ax.margins(0.08)
ax.set_title("Same corner, same throttle, different driver",
             loc="left", color=INK, fontsize=13, pad=12)
ax.set_xlabel("Distance east (m)", color=MUTED)
ax.set_ylabel("Distance north (m)", color=MUTED)
ax.grid(color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.tick_params(colors=MUTED, length=0)
for side in ax.spines.values():
    side.set_visible(False)
ax.legend(frameon=False, labelcolor=INK, loc="best")
out = Path(__file__).resolve().parents[1] / "output"
out.mkdir(exist_ok=True)
fig.savefig(out / "step2_slide.png", bbox_inches="tight", facecolor="white")
print(f"Saved {out / 'step2_slide.png'}")
