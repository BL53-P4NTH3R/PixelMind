# Week 13: The domain gap experiment

[DrainSight](../README.md) · [Reading list](../PAPERS.md) · [Roadmap](../../../ROADMAP.md)

**Goal.** Answer the research question with numbers.

## Read

- [Siméoni et al. 2026, DINOv3](https://arxiv.org/abs/2508.10104). Look for: frozen features as a cheap baseline.
- [Haurum & Moeslund 2021, Sewer-ML](https://arxiv.org/abs/2103.10895). Look for: how the defect classes and the cost-weighted metric were chosen.

## Build

- [ ] Train on public data only. Test on your frozen local test set.
- [ ] Add 25, 50, 100, then all local training images. Use three seeds each.
- [ ] Add a frozen-DINOv3 baseline with a small head.
- [ ] Plot score against the number of local images, with the spread across seeds.

## Done when

One figure that answers: how many local labels win the loss back?

**Write down:** The figure, and the gap at zero local labels.

**Short week (2 hours):** One seed, three points.

## Notes

Results, surprises, and links to commits go here.
