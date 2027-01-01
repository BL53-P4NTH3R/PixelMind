# Week 24: Uncertainty, in two dimensions

[DriftCheck](../README.md) · [Reading list](../PAPERS.md) · [Roadmap](../../../ROADMAP.md)

**Goal.** Make consistency obvious before you touch a real system.

## Read

- [Cadena et al. 2016, Past, Present, and Future of SLAM](https://arxiv.org/abs/1606.05830). Look for: the open problems section; list which are still open.
- [Kendall & Gal 2017, What Uncertainties Do We Need?](https://arxiv.org/abs/1703.04977). Look for: aleatoric against epistemic, in your own words.

## Build

- [ ] Write a 2D robot EKF with landmarks in NumPy.
- [ ] Run it 50 times. Compute NEES and compare it with the chi-square bounds.
- [ ] Lie to the filter about its noise and watch NEES leave the bounds.
- [ ] Search for new papers on VIO covariance in poor light. Update `PAPERS.md`.
- [ ] Write the research question again in one sentence. Change it if the search says so.

## Done when

Two plots, one honest filter and one overconfident one, explained in five sentences.

**Write down:** Average NEES for both filters.

**Short week (2 hours):** The EKF, one run.

## Notes

Results, surprises, and links to commits go here.
