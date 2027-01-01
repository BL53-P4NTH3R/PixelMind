# Build 5: SortArm

**See waste, pick it, put it in the right bin.** Weeks 41 to 46.

## The problem

Once waste is out of a drain or a bin, someone sorts it by hand. SortArm is a simulated arm that sees a cluttered pile, picks an item and sorts it. It extends [BinWise](https://github.com/BL53-P4NTH3R/binWise) from 'is the bin full' to 'what is in it'.

**Who it is for:** Recycling operators later. For now, your understanding of robot learning.

**What ships:** A replay page on the platform: each attempt with what the camera saw, what was chosen, and whether it worked.

## The research question

> In clutter, does a fine-tuned waste segmenter lead to more successful picks than a text-prompted one, or does grasping fail first either way?

Better masks are often assumed to mean better picks. Measuring the whole chain tests that.

## The robot link

Manipulation in simulation. No arm is needed.

## Weeks

| Week | Work | Done when |
| :--- | :--- | :--- |
| 41 | [An arm that picks one block](weeks/Week-41-An-arm-that-picks-one-block.md) | Success rate over 50 trials, with a reason for each failure. |
| 42 | [See waste in a pile](weeks/Week-42-See-waste-in-a-pile.md) | Per-class IoU for both, and 30 seeded piles ready. |
| 43 | [Where to grip](weeks/Week-43-Where-to-grip.md) | Grasp success on single objects, by shape. |
| 44 | [The whole chain](weeks/Week-44-The-whole-chain.md) | A failure breakdown for three runs: fine-tuned, prompted and perfect mask. |
| 45 | [Learn it from examples](weeks/Week-45-Learn-it-from-examples.md) | ACT against the script on the same unseen positions. |
| 46 | [Ship SortArm and catch up](weeks/Week-46-Ship-SortArm-and-catch-up.md) | The replay page is public, and the pilot has a name and a date. |

## Data

| Source | Access and licence | Use |
| :--- | :--- | :--- |
| [ZeroWaste](https://github.com/dbash/zerowaste) | MIT repo; check the dataset terms | Waste on a real conveyor, with masks. |
| Your simulated piles | you | Fixed seeds, so both methods face the same piles. |

## Tools

| Tool | Licence | Use |
| :--- | :--- | :--- |
| [MuJoCo](https://github.com/google-deepmind/mujoco) | Apache 2.0 | Simulation |
| [LeRobot](https://huggingface.co/docs/lerobot/en) | Apache 2.0 | ACT and SmolVLA training |
| [Contact-GraspNet](https://github.com/NVlabs/contact_graspnet) | NVIDIA licence PDF; read it | Learned grasps, optional |

**Licence watch.** Contact-GraspNet ships its own licence PDF. Treat it as research-only until you have read it.

## What could go wrong

| Risk | Plan |
| :--- | :--- |
| Robot learning needs a big GPU | ACT on one task in Colab. SmolVLA is optional. |
| Six weeks is short | The scripted picker is enough to answer the question. Learning is the extra. |

## Code

All code for this build lives in one place and grows each week. Create `src/`, `configs/` and `tests/` here when you first need them. Website code goes in `platform/` at the top of the repository.
