# Build 2: SiteScan

**Measure a real place from a phone video.** Weeks 16 to 23.

## The problem

To quote, repair or redesign a drain you need its width, depth and slope. SiteScan turns a phone walk-through into a 3D model you can measure in the browser, with an honest error estimate beside each measurement.

**Who it is for:** Site engineers, the AUTO-DIR redesign (real drain sizes decide wheel and chassis size), and anyone who needs a quick survey without a laser scanner.

**What ships:** A web viewer: upload a video, walk around the 3D scene, click two points, read a distance with its error.

## The research question

> For phone video of low-texture concrete, how does measurement error change with a printed marker, with lighting, and between classical SfM and feed-forward models?

Papers usually report error on benchmark scenes. Error in centimetres, on wet concrete, from a cheap phone, is what a user needs to know.

## The robot link

Camera calibration, frames and metric scale from here are reused in Builds 3 and 4.

## Weeks

| Week | Work | Done when |
| :--- | :--- | :--- |
| 16 | [What a camera really measures](weeks/Week-16-What-a-camera-really-measures.md) | Your intrinsics, OpenCV's and the repeat, side by side. |
| 17 | [Metric scale from a printed tag](weeks/Week-17-Metric-scale-from-a-printed-tag.md) | A plot that tells you how far away a tag can be before you stop trusting it. |
| 18 | [Two views, by hand](weeks/Week-18-Two-views-by-hand.md) | A five-view point cloud that looks like the scene, from your own code. |
| 19 | [A pipeline you can trust](weeks/Week-19-A-pipeline-you-can-trust.md) | Thirty measured distances against thirty tape distances. |
| 20 | [Classical against feed-forward](weeks/Week-20-Classical-against-feed-forward.md) | A table of method by condition, error in cm. |
| 21 | [Splats and surfaces](weeks/Week-21-Splats-and-surfaces.md) | One splat scene, with measured error beside the sparse result. |
| 22 | [Measure in the browser](weeks/Week-22-Measure-in-the-browser.md) | Someone else measures a door from your scene and gets close to the tape value. |
| 23 | [Ship SiteScan and catch up](weeks/Week-23-Ship-SiteScan-and-catch-up.md) | The module is public, and AUTO-DIR has real drain dimensions. |

## Data

| Source | Access and licence | Use |
| :--- | :--- | :--- |
| Your own scenes, tape-measured | you | Three scenes, ten measured distances each. This is the ground truth. |
| [ETH3D](https://www.eth3d.net/) | See site | Laser ground truth, to check your pipeline before trusting it. |

## Tools

| Tool | Licence | Use |
| :--- | :--- | :--- |
| [COLMAP](https://colmap.github.io/) | BSD | Classical SfM |
| [gsplat](https://github.com/nerfstudio-project/gsplat) | Apache 2.0 | Splat training |
| [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) | Apache 2.0 code; check each checkpoint | Feed-forward geometry |
| [VGGT](https://github.com/facebookresearch/vggt) | VGGT License | Comparison only until you read the terms |
| [Spark](https://github.com/sparkjsdev/spark) | MIT | Splats in three.js |
| [AprilTag](https://github.com/AprilRobotics/apriltag) | BSD 2-Clause | Metric scale |

**Licence watch.** The reference 2D Gaussian Splatting code uses the Gaussian-Splatting License, which is a research licence. Use gsplat in the product and keep the reference code for study.

## What could go wrong

| Risk | Plan |
| :--- | :--- |
| No local GPU | Train on Colab or Kaggle with short clips. Keep scenes small. |
| Wet or plain concrete fails to match | That is a finding. Record it and try the marker. |
| The viewer grows forever | Only orbit, pick two points, and show distance. |

## Code

All code for this build lives in one place and grows each week. Create `src/`, `configs/` and `tests/` here when you first need them. Website code goes in `platform/` at the top of the repository.
