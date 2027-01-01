# Week 33: Put a camera on AUTO-DIR

[RoverEyes](../README.md) · [Reading list](../PAPERS.md) · [Roadmap](../../../ROADMAP.md)

**Goal.** The rover sees, in simulation.

## Read

- [Macenski & Jambrecic 2021, SLAM Toolbox](https://doi.org/10.21105/joss.02783). Look for: what the rover already runs.

## Build

- [ ] Run the existing Gazebo launch and Nav2 on your machine. Note anything that breaks.
- [ ] Agree with the AUTO-DIR team on camera position, frame name and topic.
- [ ] Add camera and light to the xacro. Publish `/camera/image_raw/compressed`, which the operator app already expects.
- [ ] Check the optical frame in RViz against the lidar.

## Done when

The operator app shows live simulated video while the rover drives.

**Write down:** Camera frame rate in simulation.

**Short week (2 hours):** The rover driving in simulation.

## Notes

Results, surprises, and links to commits go here.
