"""Draw the fastest lap of Silverstone and save the line for the Step 4 driver."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

from gt_autonomy.grip import Car
from gt_autonomy.raceline import Limits, clock, fastest_lap
from gt_autonomy.track import load

INK, MUTED, GRID, ROAD = "#191919", "#666666", "#e7e7e7", "#efefef"
SPEED = LinearSegmentedColormap.from_list("speed", ["#9dc8f7", "#338ced", "#0e3d7e"])

track = load("Silverstone")
lap = fastest_lap(track, Limits(Car()))
kmh = lap.v * 3.6
x, y = track.offset(lap.n)

fig, (top, low) = plt.subplots(2, 1, figsize=(7, 9.6), dpi=170,
                               gridspec_kw={"height_ratios": [3.1, 1], "hspace": 0.02})
lx, ly = track.offset(track.left)
rx, ry = track.offset(-track.right)
top.fill(np.r_[lx, lx[0], rx[0], rx[::-1]], np.r_[ly, ly[0], ry[0], ry[::-1]],
         color=ROAD, lw=0)
for ex, ey in ((lx, ly), (rx, ry)):
    top.plot(np.r_[ex, ex[0]], np.r_[ey, ey[0]], color="#c2c2c2", lw=0.6)
points = np.c_[np.r_[x, x[0]], np.r_[y, y[0]]]
line = LineCollection(np.stack([points[:-1], points[1:]], axis=1), cmap=SPEED,
                      array=kmh, lw=2.4, capstyle="round")
top.add_collection(line)

slow, fast = int(np.argmin(kmh)), int(np.argmax(kmh))
centre = np.array([x.mean(), y.mean()])
for i, text in ((slow, f"Slowest: {kmh[slow]:.0f} km/h"),
                (fast, f"Fastest: {kmh[fast]:.0f} km/h"), (0, "Start of lap")):
    out = np.array([x[i], y[i]]) - centre
    out = out / np.hypot(*out) * 48
    if i == fast:
        out = np.array([42, 4])                   # clear of the colour key
    top.annotate(text, (x[i], y[i]), xytext=out, textcoords="offset points",
                 ha="left" if out[0] > 0 else "right", va="center",
                 color=INK, fontsize=9.5,
                 arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.9))
top.set_aspect("equal")
top.margins(0.2, 0.06)
top.axis("off")
top.set_title(f"Fastest Silverstone lap for our car: {clock(lap.time)}",
              loc="left", color=INK, fontsize=13)
bar = fig.colorbar(line, ax=top, orientation="horizontal", shrink=0.45,
                   aspect=30, pad=0.02)
bar.set_label("Speed (km/h)", color=MUTED)
bar.outline.set_visible(False)
bar.ax.tick_params(colors=MUTED, length=0)

low.plot(track.s / 1000, kmh, color="#257de0", lw=2)
low.set_xlabel("Distance around the lap (km)", color=MUTED)
low.set_ylabel("Speed (km/h)", color=MUTED)
low.set_ylim(0, 290)
low.set_xlim(0, track.length / 1000)
low.grid(axis="y", color=GRID, lw=0.8)
low.tick_params(colors=MUTED, length=0)
for side in ("top", "right", "left"):
    low.spines[side].set_visible(False)
low.spines["bottom"].set_color("#c2c2c2")

out = Path(__file__).resolve().parents[1] / "output"
out.mkdir(exist_ok=True)
fig.savefig(out / "step3_silverstone.png", bbox_inches="tight", facecolor="white")
np.savetxt(out / "silverstone_line.csv",
           np.c_[track.s, x, y, lap.n, lap.v, lap.curvature, lap.ax, lap.t],
           delimiter=",", fmt="%.5f", comments="",
           header="s_m,x_m,y_m,offset_m,speed_mps,curvature_1pm,ax_mps2,t_s")
print(f"Lap {clock(lap.time)}. Saved the picture and the line to {out}")
