# Week 11: From boxes to area blocked

[DrainSight](../README.md) · [Reading list](../PAPERS.md) · [Roadmap](../../../ROADMAP.md)

**Goal.** Report how much of the opening is blocked, not just that something is there.

## Read

- [Xie et al. 2021, SegFormer](https://arxiv.org/abs/2105.15203). Look for: the decoder, which is small enough to rewrite yourself.
- [Ravi et al. 2025, SAM 2](https://arxiv.org/abs/2408.00714). Look for: the memory module for video.
- [Culvert-Sewer Defects, enhanced FPN 2024](https://arxiv.org/abs/2408.10181). Look for: the class list and how imbalance is handled.

## Build

- [ ] Write the SegFormer decoder yourself on a pretrained encoder.
- [ ] Train on your masks plus the Zenodo culvert images.
- [ ] Compute blocked fraction = obstruction area / opening area.
- [ ] Have two people estimate the fraction by eye on 30 photos and compare.

## Done when

Blocked fraction on 30 photos, plotted against the human estimates.

**Write down:** Mean absolute difference from the human estimates, and the humans' difference from each other.

**Short week (2 hours):** Masks from SAM 2 on 10 photos, no training.

## Notes

Results, surprises, and links to commits go here.
