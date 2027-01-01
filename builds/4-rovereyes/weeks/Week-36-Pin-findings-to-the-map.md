# Week 36: Pin findings to the map

[RoverEyes](../README.md) · [Reading list](../PAPERS.md) · [Roadmap](../../../ROADMAP.md)

**Goal.** Every finding has a place.

## Read

- [Huang et al. 2023, Visual Language Maps](https://arxiv.org/abs/2210.05714). Look for: fusing image features into a top-down map.
- [Gu et al. 2024, ConceptGraphs](https://arxiv.org/abs/2309.16650). Look for: object-level maps instead of pixel-level.

## Build

- [ ] Calibrate camera to lidar in simulation, where you can check the answer.
- [ ] Project each detection to the wall or floor.
- [ ] Merge repeat sightings of one object.
- [ ] Score position error against the ground truth file.

## Done when

A map with findings, and position error for each.

**Write down:** Median position error, in cm.

**Short week (2 hours):** Findings placed at the rover's own position.

## Notes

Results, surprises, and links to commits go here.
