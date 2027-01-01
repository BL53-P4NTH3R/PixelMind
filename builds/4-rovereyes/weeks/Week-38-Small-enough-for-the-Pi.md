# Week 38: Small enough for the Pi

[RoverEyes](../README.md) · [Reading list](../PAPERS.md) · [Roadmap](../../../ROADMAP.md)

**Goal.** Know the price of running on board.

## Read

- [Jacob et al. 2018, Integer-only inference](https://arxiv.org/abs/1712.05877). Look for: the scale and zero-point arithmetic.

## Build

- [ ] Quantise to 8-bit. Calibrate on local images.
- [ ] Measure mAP loss on the Build 1 test set, per class.
- [ ] Measure speed, temperature and power on a Raspberry Pi 4 for ten minutes.
- [ ] Work out the frame rate you need from the speed limit and field of view.

## Done when

A table: model, mAP, frames per second, temperature.

**Write down:** Frames per second after ten minutes.

**Short week (2 hours):** Measure on your laptop's CPU.

## Notes

Results, surprises, and links to commits go here.
