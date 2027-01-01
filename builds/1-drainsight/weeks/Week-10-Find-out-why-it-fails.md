# Week 10: Find out why it fails

[DrainSight](../README.md) · [Reading list](../PAPERS.md) · [Roadmap](../../../ROADMAP.md)

**Goal.** Replace 'the mAP is low' with named, counted causes.

## Read

- [Guo et al. 2017, On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599). Look for: reliability diagrams and temperature scaling.
- [Zhao et al. 2024, DETRs Beat YOLOs (RT-DETR)](https://arxiv.org/abs/2304.08069). Look for: why no NMS step is needed.

## Build

- [ ] Look at every test error by eye. Tag each: missed small, wrong class, duplicate, bad label, too dark, other.
- [ ] Draw a reliability diagram. Apply temperature scaling.
- [ ] Choose the operating threshold from cost: what does a missed blockage cost against a false alarm?
- [ ] Fix the largest cause only, then retrain once.

## Done when

A table of error causes with counts, and one before/after result.

**Write down:** Top three error causes with counts.

**Short week (2 hours):** Tag 30 errors.

## Notes

Results, surprises, and links to commits go here.
