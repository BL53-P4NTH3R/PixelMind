# Week 29: Try to fix it cheaply

[DriftCheck](../README.md) · [Reading list](../PAPERS.md) · [Roadmap](../../../ROADMAP.md)

**Goal.** One simple correction, tested fairly.

## Read

- [Guo et al. 2020, Zero-DCE](https://arxiv.org/abs/2001.06826). Look for: the no-reference losses.
- [Statistical Uncertainty Learning for VIO 2025](https://arxiv.org/abs/2510.01648). Look for: how measurement uncertainty is estimated without labels.
- [Qiu et al. 2025, MAC-VO](https://arxiv.org/abs/2409.09479). Look for: how the learned covariance is trained and checked.

## Build

- [ ] Baseline A: brighten images with Zero-DCE first.
- [ ] Baseline B: inflate visual noise by one constant.
- [ ] Your idea: scale visual noise by an image-quality signal such as track count or gradient strength.
- [ ] Tune on two sequences. Test on others. Never mix them.

## Done when

A table: no fix, A, B, yours. It counts even if yours loses.

**Write down:** Coverage and ATE for each.

**Short week (2 hours):** Baseline B only.

## Notes

Results, surprises, and links to commits go here.
