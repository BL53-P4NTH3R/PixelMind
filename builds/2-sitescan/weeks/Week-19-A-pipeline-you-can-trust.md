# Week 19: A pipeline you can trust

[SiteScan](../README.md) · [Reading list](../PAPERS.md) · [Roadmap](../../../ROADMAP.md)

**Goal.** Know the real error of COLMAP on your scenes.

## Read

- [Pan et al. 2024, Global Structure-from-Motion Revisited](https://arxiv.org/abs/2407.20219). Look for: what global SfM trades against incremental.
- [Schönberger & Frahm 2016, Structure-from-Motion Revisited](https://doi.org/10.1109/CVPR.2016.445). Look for: next-best-view choice and why images fail to register.

## Build

- [ ] Film three scenes with a tag in view. Tape-measure ten distances in each.
- [ ] Script it: video, sharp frames, COLMAP, scale from the tag.
- [ ] Run one ETH3D scene first to check the script.
- [ ] Report error in centimetres and in percent.

## Done when

Thirty measured distances against thirty tape distances.

**Write down:** Median and worst error, in cm.

**Short week (2 hours):** One scene, five distances.

## Notes

Results, surprises, and links to commits go here.
