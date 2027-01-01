# Week 28: Turn the lights down

[DriftCheck](../README.md) · [Reading list](../PAPERS.md) · [Roadmap](../../../ROADMAP.md)

**Goal.** A controlled, documented loss of light.

## Read

- [Wang et al. 2020, TartanAir](https://arxiv.org/abs/2003.14338). Look for: which sequences are dark.
- [Xu et al. 2025, AirSLAM](https://arxiv.org/abs/2408.03520). Look for: how lighting robustness was evaluated.

## Build

- [ ] Write a degradation tool: less light, sensor noise, motion blur. Five fixed levels.
- [ ] Base the noise model on dark frames from your own camera.
- [ ] Rerun OpenVINS at each level, five times.
- [ ] Plot error and coverage against light level on one page.

## Done when

The main figure of the study: does coverage fall before error explodes?

**Write down:** Coverage and ATE at each level.

**Short week (2 hours):** Two levels, one sequence.

## Notes

Results, surprises, and links to commits go here.
