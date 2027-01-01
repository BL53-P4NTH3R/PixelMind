# Week 39: Look again when unsure

[RoverEyes](../README.md) · [Reading list](../PAPERS.md) · [Roadmap](../../../ROADMAP.md)

**Goal.** The experiment of this build.

## Read

- [Macenski et al. 2020, The Marathon 2](https://arxiv.org/abs/2003.00368). Look for: the behaviour tree and recovery design.
- [Shah et al. 2023, ViNT](https://arxiv.org/abs/2306.14846). Look for: image goals in place of a metric map.
- [Sridhar et al. 2024, NoMaD](https://arxiv.org/abs/2310.07896). Look for: one policy for exploring and for reaching a goal.

## Build

- [ ] Baseline: drive straight through once.
- [ ] Second policy: stop and re-look at low-confidence findings.
- [ ] Run both on the two test worlds, ten seeds each.
- [ ] Count defects found, false alarms, metres and minutes.

## Done when

Defects found per metre for both policies, with the spread.

**Write down:** The difference, and whether it exceeds the spread.

**Short week (2 hours):** One world, three seeds.

## Notes

Results, surprises, and links to commits go here.
