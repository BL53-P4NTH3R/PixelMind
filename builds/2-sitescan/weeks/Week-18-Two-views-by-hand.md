# Week 18: Two views, by hand

[SiteScan](../README.md) · [Reading list](../PAPERS.md) · [Roadmap](../../../ROADMAP.md)

**Goal.** Build the smallest structure-from-motion system that works.

## Read

- [Lindenberger et al. 2023, LightGlue](https://arxiv.org/abs/2306.13643). Look for: when matching stops early.
- [Schönberger & Frahm 2016, Structure-from-Motion Revisited](https://doi.org/10.1109/CVPR.2016.445). Look for: next-best-view choice and why images fail to register.

## Build

- [ ] Write the eight-point algorithm with normalisation. Add RANSAC.
- [ ] Recover pose, triangulate, then bundle-adjust with `scipy.optimize.least_squares`.
- [ ] Extend to five images.
- [ ] Swap ORB for LightGlue matches and compare inliers on plain concrete.

## Done when

A five-view point cloud that looks like the scene, from your own code.

**Write down:** Inlier ratio, ORB against LightGlue.

**Short week (2 hours):** Two views with OpenCV calls.

## Notes

Results, surprises, and links to commits go here.
