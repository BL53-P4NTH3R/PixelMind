# Week 25: Score a trajectory properly

[DriftCheck](../README.md) · [Reading list](../PAPERS.md) · [Roadmap](../../../ROADMAP.md)

**Goal.** An evaluation tool you wrote and understand.

## Read

- [Zhang & Scaramuzza 2018, Trajectory evaluation tutorial](https://doi.org/10.1109/IROS.2018.8593941). Look for: which alignment is right for VIO, and why.
- [Burri et al. 2016, The EuRoC MAV datasets](https://doi.org/10.1177/0278364915620033). Look for: how ground truth was made.

## Build

- [ ] Implement alignment, ATE and RPE. For VIO align position and yaw only, and explain why.
- [ ] Check against `evo` on the same files.
- [ ] Add unit tests with trajectories whose answer you know.

## Done when

Your numbers match `evo` to three decimals on EuRoC.

**Write down:** The difference from `evo`.

**Short week (2 hours):** ATE only.

## Notes

Results, surprises, and links to commits go here.
