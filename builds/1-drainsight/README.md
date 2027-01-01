# Build 1: DrainSight

**Find what is blocking a drain from a photo or video.** Weeks 08 to 15.

## The problem

Blocked drains flood streets, and inspection is usually someone looking in and writing a note. DrainSight turns photos and video of drains into labelled, located, countable observations that a person can review.

**Who it is for:** Campus works departments, local drainage teams, and the operator of the [AUTO-DIR](https://github.com/BL53-P4NTH3R/AUTO-DIR) rover.

**What ships:** A public page where anyone uploads a drain photo or clip and gets labelled findings, a severity they can correct, and a downloadable report.

## The research question

> A detector trained on public culvert and litter images from other countries: how much does it lose on open drains here, and how many local labels win that back?

Most public data I found shows closed pipes in Denmark and the US or culverts in Australia. Open roadside drains look different, so a small honest local test set is a real contribution.

## The robot link

The model becomes AUTO-DIR's eyes in Build 4. AUTO-DIR's own design notes list automatic defect inference as future work.

## Weeks

| Week | Work | Done when |
| :--- | :--- | :--- |
| 08 | [See the problem and collect real drains](weeks/Week-08-See-the-problem-and-collect-real-drains.md) | `labels.md` is clear enough that a friend labels 20 photos and agrees with you on most of them. |
| 09 | [Labels and a first detector](weeks/Week-09-Labels-and-a-first-detector.md) | One command trains, and one command prints mAP per class on the frozen test list. |
| 10 | [Find out why it fails](weeks/Week-10-Find-out-why-it-fails.md) | A table of error causes with counts, and one before/after result. |
| 11 | [From boxes to area blocked](weeks/Week-11-From-boxes-to-area-blocked.md) | Blocked fraction on 30 photos, plotted against the human estimates. |
| 12 | [Platform v0 goes live](weeks/Week-12-Platform-v0-goes-live.md) | A friend on their own phone uploads a photo and gets a result without your help. |
| 13 | [The domain gap experiment](weeks/Week-13-The-domain-gap-experiment.md) | One figure that answers: how many local labels win the loss back? |
| 14 | [Video, counting and a report](weeks/Week-14-Video-counting-and-a-report.md) | Counts on five clips beside the hand counts, and a report made from one of them. |
| 15 | [Ship DrainSight and catch up](weeks/Week-15-Ship-DrainSight-and-catch-up.md) | A stranger can open the link, understand it and try it. |

## Data

| Source | Access and licence | Use |
| :--- | :--- | :--- |
| Your own drain photos | you | Collected in Week 08. This is the test set that matters. |
| [Culvert blockage SIC + VHD](https://zenodo.org/record/7623641) | CC BY 4.0, open, 3.3 GB zip | Synthetic and lab images of blocked culverts. |
| [TACO](https://github.com/pedropro/TACO) | MIT repo; check each image's licence | Litter in the wild, with masks. |
| [Sewer-ML](https://vap.aau.dk/?p=2333) | By request form; page states no licence | 1.3 million images. Request it in Week 08 and take a subset. |
| Culvert-Sewer Defects (CSDD) | No public link found in the paper | Email the authors. Do not plan around getting it. |

## Tools

| Tool | Licence | Use |
| :--- | :--- | :--- |
| [RF-DETR](https://github.com/roboflow/rf-detr) | Apache 2.0 | Default detector |
| [SAM 2](https://github.com/facebookresearch/sam2) | Apache 2.0 | Masks and label assistance |
| [SAM 3](https://github.com/facebookresearch/sam3) | SAM License | Read the terms before shipping it |
| [CVAT](https://github.com/cvat-ai/cvat) | MIT | Labelling |
| [ByteTrack](https://github.com/FoundationVision/ByteTrack) | MIT | Tracking |

**Licence watch.** Ultralytics YOLO is AGPL-3.0, and Ultralytics says this also covers models you train with it. That rules it out of any closed-source product, so RF-DETR is the default here. Use YOLO only for a comparison.

## What could go wrong

| Risk | Plan |
| :--- | :--- |
| Too few local photos | Ask five friends for 30 photos each. 150 real ones are enough to start. |
| Labelling eats the month | Label at most 300 images by hand. Let SAM 2 draft masks. |
| Faces and number plates in photos | Blur them before anything is committed or uploaded. |

## Code

All code for this build lives in one place and grows each week. Create `src/`, `configs/` and `tests/` here when you first need them. Website code goes in `platform/` at the top of the repository.
