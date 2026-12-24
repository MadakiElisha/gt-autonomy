"""Step 3a: load a real circuit and describe it by distance along its centre.

Track data: TUMFTM racetrack-database (LGPL-3.0),
https://github.com/TUMFTM/racetrack-database
It is downloaded to data/ on first use and is not stored in this repository.
"""
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.interpolate import splev, splprep

URL = "https://raw.githubusercontent.com/TUMFTM/racetrack-database/master/tracks/{}.csv"
DATA = Path(__file__).resolve().parents[2] / "data" / "tracks"


@dataclass(frozen=True)
class Track:
    """A closed circuit sampled at even spacing ds. The last point is not a repeat."""
    x: np.ndarray
    y: np.ndarray
    heading: np.ndarray
    curvature: np.ndarray        # positive turns left, 1/m
    left: np.ndarray             # distance from centre to left edge, m
    right: np.ndarray
    ds: float

    @property
    def length(self):
        return self.ds * len(self.x)

    @property
    def s(self):
        return self.ds * np.arange(len(self.x))

    def offset(self, n):
        """Points n metres to the left of the centre line."""
        return self.x - n * np.sin(self.heading), self.y + n * np.cos(self.heading)


def from_points(x, y, right, left, spacing=5.0, smoothing=0.15):
    """Fit a smooth closed curve. smoothing is the typical deviation allowed, m."""
    def close(a):
        return np.append(a, a[0])
    w = len(x) * smoothing ** 2
    spline, u = splprep([close(x), close(y)], s=w, per=True)
    fine = np.linspace(0, 1, 40 * len(x) + 1)
    fx, fy = splev(fine, spline)
    dist = np.append(0, np.cumsum(np.hypot(np.diff(fx), np.diff(fy))))
    count = round(dist[-1] / spacing)
    ds = dist[-1] / count
    at = np.interp(ds * np.arange(count), dist, fine)
    px, py = splev(at, spline)
    dx, dy = splev(at, spline, der=1)
    ddx, ddy = splev(at, spline, der=2)
    return Track(np.array(px), np.array(py), np.unwrap(np.arctan2(dy, dx)),
                 (dx * ddy - dy * ddx) / np.hypot(dx, dy) ** 3,
                 np.interp(at, u, close(left)), np.interp(at, u, close(right)), ds)


def load(name="Silverstone", **kwargs):
    path = DATA / f"{name}.csv"
    if not path.exists():
        print(f"Downloading {name} track data to {path}")
        with urlopen(URL.format(name), timeout=30) as reply:
            content = reply.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    x, y, right, left = np.loadtxt(path, delimiter=",").T
    return from_points(x, y, right, left, **kwargs)
