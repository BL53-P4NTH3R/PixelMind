# Week 26: Run a real VIO system

[DriftCheck](../README.md) · [Reading list](../PAPERS.md) · [Roadmap](../../../ROADMAP.md)

**Goal.** OpenVINS on EuRoC, repeatable.

## Read

- [Geneva et al. 2020, OpenVINS](https://doi.org/10.1109/ICRA40945.2020.9196524). Look for: the filter state and the consistency tests.
- [Campos et al. 2021, ORB-SLAM3](https://arxiv.org/abs/2007.11898). Look for: the IMU initialisation.

## Build

- [ ] Build OpenVINS in Docker. Commit the Dockerfile.
- [ ] Run three EuRoC sequences five times each.
- [ ] Compare with published numbers and explain differences.
- [ ] Optional: ORB-SLAM3 as an accuracy reference.

## Done when

A table of five-run medians, made by one script.

**Write down:** ATE per sequence, with spread.

**Short week (2 hours):** One sequence, one run.

## Notes

Results, surprises, and links to commits go here.
