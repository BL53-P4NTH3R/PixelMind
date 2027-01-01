# Week 43: Where to grip

[SortArm](../README.md) · [Reading list](../PAPERS.md) · [Roadmap](../../../ROADMAP.md)

**Goal.** From mask and depth to a grasp.

## Read

- [Sundermeyer et al. 2021, Contact-GraspNet](https://arxiv.org/abs/2103.14127). Look for: how a grasp is parameterised by a contact point.
- [Wen et al. 2024, FoundationPose](https://arxiv.org/abs/2312.08344). Look for: what it needs to know about an object first.

## Build

- [ ] Write a simple planner: top-down, from the mask's shape and the depth.
- [ ] Reject grasps that collide or are wider than the gripper.
- [ ] Optional: Contact-GraspNet on the same scenes.
- [ ] Record why each grasp was chosen.

## Done when

Grasp success on single objects, by shape.

**Write down:** Success rate by shape.

**Short week (2 hours):** The top-down planner on boxes.

## Notes

Results, surprises, and links to commits go here.
