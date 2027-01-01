# Week 42: See waste in a pile

[SortArm](../README.md) · [Reading list](../PAPERS.md) · [Roadmap](../../../ROADMAP.md)

**Goal.** Two ways to segment clutter.

## Read

- [Bashkirova et al. 2022, ZeroWaste](https://arxiv.org/abs/2106.02740). Look for: why clutter and soft objects break segmenters.
- [Carion et al. 2026, SAM 3](https://arxiv.org/abs/2511.16719). Look for: what a 'concept prompt' can and cannot express.

## Build

- [ ] Fine-tune your segmenter on ZeroWaste.
- [ ] Run a text-prompted model on the same images.
- [ ] Compare per class. Look closely at soft plastic.
- [ ] Build cluttered piles in simulation with fixed seeds.

## Done when

Per-class IoU for both, and 30 seeded piles ready.

**Write down:** IoU per class.

**Short week (2 hours):** The text-prompted model on 20 images.

## Notes

Results, surprises, and links to commits go here.
