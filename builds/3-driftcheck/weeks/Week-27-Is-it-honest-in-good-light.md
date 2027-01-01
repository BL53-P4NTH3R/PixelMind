# Week 27: Is it honest in good light?

[DriftCheck](../README.md) · [Reading list](../PAPERS.md) · [Roadmap](../../../ROADMAP.md)

**Goal.** Consistency of a real filter on clean data.

## Read

- [Geneva et al. 2020, OpenVINS](https://doi.org/10.1109/ICRA40945.2020.9196524). Look for: the filter state and the consistency tests.
- [Forster et al. 2016, On-Manifold Preintegration](https://arxiv.org/abs/1512.02363). Look for: what is preintegrated, and how its covariance grows.

## Build

- [ ] Export pose and covariance at every step.
- [ ] Compute NEES over time for position and orientation.
- [ ] Compute coverage: how often is the truth inside the stated 95% region?
- [ ] Check the frame that the covariance is expressed in. Most mistakes live here.

## Done when

Coverage on three clean sequences. This is the reference for everything after.

**Write down:** Coverage at the 95% level.

**Short week (2 hours):** Position only, one sequence.

## Notes

Results, surprises, and links to commits go here.
