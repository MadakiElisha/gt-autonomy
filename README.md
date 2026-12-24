# gt-autonomy

An autonomous GT car that learns its grip limit while racing, with a drone scouting the track ahead.

## Roadmap

- [x] 1. Grip model (tyres, downforce, weight transfer)
- [x] 2. Full moving car model
- [x] 3. Track and minimum-time racing line
- [ ] 4. Real-time MPC driver (4a: drives full laps, done; 4b: real time)
- [ ] 5. Live grip learning
- [ ] 6. Drone scout
- [ ] 7. ROS 2, telemetry validation and report

## Start

```bash
source env.sh
pip install -e ".[dev]"
pytest
python -m gt_autonomy.grip
python -m gt_autonomy.vehicle
python examples/step2_slide.py
python -m gt_autonomy.raceline
python examples/step3_silverstone.py
python -m gt_autonomy.mpc          # three full laps, takes several minutes
python examples/step4_damp_corner.py
```

Run `source env.sh` in each new terminal. It changes only that terminal.

## Isolation rules

- Python packages go in this project's `.venv`, never system-wide.
- ROS 2, Gazebo and PX4 for this project run in a container from Step 6.
- The project uses ROS domain 42 and its own Gazebo partition.

Car parameters are representative of a GT3-type car, not measured from a real one.

Track data comes from the [TUMFTM racetrack-database](https://github.com/TUMFTM/racetrack-database) (LGPL-3.0). It is downloaded on first use and not stored here.
