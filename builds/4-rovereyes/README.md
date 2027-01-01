# Build 4: RoverEyes

**Give AUTO-DIR a camera that matters.** Weeks 33 to 40.

## The problem

AUTO-DIR drives with lidar and wheel encoders. Its description has no camera yet. RoverEyes adds one, runs the DrainSight model on board, pins each finding to the map, and sends the inspection to the website.

**Who it is for:** The AUTO-DIR operator and the person who reads the inspection afterwards.

**What ships:** A simulated inspection that ends as a page on the platform: map, route, findings at their positions, and evidence images.

## The research question

> When the rover may turn back to look again at uncertain detections, how many more real defects does it find per metre driven, and what does on-board inference cost in accuracy and speed?

Detection papers score images. An inspector cares about defects found per run.

## The robot link

This is the robotics build. Work in simulation first. Hardware is a bonus, not a condition.

## Weeks

| Week | Work | Done when |
| :--- | :--- | :--- |
| 33 | [Put a camera on AUTO-DIR](weeks/Week-33-Put-a-camera-on-AUTO-DIR.md) | The operator app shows live simulated video while the rover drives. |
| 34 | [A drain to drive through](weeks/Week-34-A-drain-to-drive-through.md) | Five worlds generated from seeds, with a ground truth file each. |
| 35 | [Detector as a ROS 2 node](weeks/Week-35-Detector-as-a-ROS-2-node.md) | Detections overlay on the operator video, and the delay is known. |
| 36 | [Pin findings to the map](weeks/Week-36-Pin-findings-to-the-map.md) | A map with findings, and position error for each. |
| 37 | [From rover to website](weeks/Week-37-From-rover-to-website.md) | Drive, export, upload, view, with the network cut once in the middle. |
| 38 | [Small enough for the Pi](weeks/Week-38-Small-enough-for-the-Pi.md) | A table: model, mAP, frames per second, temperature. |
| 39 | [Look again when unsure](weeks/Week-39-Look-again-when-unsure.md) | Defects found per metre for both policies, with the spread. |
| 40 | [Ship RoverEyes and catch up](weeks/Week-40-Ship-RoverEyes-and-catch-up.md) | AUTO-DIR has the code, and ten people have been asked about a pilot. |

## Data

| Source | Access and licence | Use |
| :--- | :--- | :--- |
| Your Gazebo drain world | you | Known defect positions, so scoring is exact. |
| Your Build 1 test set | you | To measure what quantisation costs. |

## Tools

| Tool | Licence | Use |
| :--- | :--- | :--- |
| [AUTO-DIR](https://github.com/BL53-P4NTH3R/AUTO-DIR) | yours | ROS 2 Jazzy, Gazebo Harmonic, Nav2 |
| [Nav2](https://github.com/ros-navigation/navigation2) | Several, per package | Navigation |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | MIT | On-board inference |

**Licence watch.** Code that changes the rover goes in the AUTO-DIR repository. PixelMind keeps the plan, experiments and results.

## What could go wrong

| Risk | Plan |
| :--- | :--- |
| Simulation is slow on your laptop | Run Gazebo headless (`gui:=false`) and lower the camera to 640x480 at 5 Hz. |
| Clash with a teammate's work on the rover | Agree on the camera frame and topic name before Week 33. |
| The Pi is too slow | Report the number. One frame per second may be enough at the rover's 0.11 m/s limit. |

## Code

All code for this build lives in one place and grows each week. Create `src/`, `configs/` and `tests/` here when you first need them. Website code goes in `platform/` at the top of the repository.
