# Week 09: Labels and a first detector

[DrainSight](../README.md) · [Reading list](../PAPERS.md) · [Roadmap](../../../ROADMAP.md)

**Goal.** A working detector, however bad, trained end to end.

## Read

- [Robinson et al. 2026, RF-DETR](https://arxiv.org/abs/2511.09554). Look for: how it does on datasets unlike COCO.
- [Liu et al. 2024, Grounding DINO](https://arxiv.org/abs/2303.05499). Look for: how text prompts become boxes.
- [Proença & Simões 2020, TACO](https://arxiv.org/abs/2003.06975). Look for: the litter taxonomy, which you can reuse.

## Build

- [ ] Split by place, not by photo: every drain is in train or test, never both. Freeze the test list in a text file.
- [ ] Label about 200 images in CVAT. Use SAM 2 to draft boxes and masks.
- [ ] Fine-tune RF-DETR on Colab. Save config, seed and weights.
- [ ] Run a zero-shot Grounding DINO baseline with your class names as prompts.

## Done when

One command trains, and one command prints mAP per class on the frozen test list.

**Write down:** mAP50 per class for both models.

**Short week (2 hours):** Label 50 images and run the zero-shot baseline.

## Notes

Results, surprises, and links to commits go here.
