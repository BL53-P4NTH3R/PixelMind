# Week 35: Detector as a ROS 2 node

[RoverEyes](../README.md) · [Reading list](../PAPERS.md) · [Roadmap](../../../ROADMAP.md)

**Goal.** DrainSight runs inside the robot.

## Read

- [Jacob et al. 2018, Integer-only inference](https://arxiv.org/abs/1712.05877). Look for: the scale and zero-point arithmetic.

## Build

- [ ] Export the detector to ONNX.
- [ ] Write a node: image in, detections out, same timestamp, newest frame only.
- [ ] Measure end-to-end delay with a bag file.
- [ ] Add a launch test.

## Done when

Detections overlay on the operator video, and the delay is known.

**Write down:** Median and worst delay, in ms.

**Short week (2 hours):** The node running on a bag file.

## Notes

Results, surprises, and links to commits go here.
