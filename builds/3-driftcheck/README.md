# Build 3: DriftCheck

**Does a robot know when it is lost in the dark?.** Weeks 24 to 32.

## The problem

A visual-inertial system reports where it is and how sure it is. In a dark drain both can be wrong, and a confident wrong answer is the dangerous case. DriftCheck measures whether the stated confidence can be trusted.

**Who it is for:** Anyone choosing or tuning a VIO system for poor light, and your own SLAM research.

**What ships:** A web tool: upload an estimated trajectory with covariance and a ground truth file, and get drift, consistency and coverage plots with a plain verdict.

## The research question

> As light falls, does a VIO filter's reported covariance still match its true error? If not, can a simple image-quality signal correct it?

This is the deepest research build. Recent papers (MAC-VO, MAC-I², LBDU-VIO) learn better covariances. A careful measurement of when the standard ones fail, and a cheap correction as a baseline, sits beside them. Re-check the gap in Week 24, because this area moves monthly.

## The robot link

AUTO-DIR works in the dark. This tells it when to stop trusting its camera.

## Weeks

| Week | Work | Done when |
| :--- | :--- | :--- |
| 24 | [Uncertainty, in two dimensions](weeks/Week-24-Uncertainty-in-two-dimensions.md) | Two plots, one honest filter and one overconfident one, explained in five sentences. |
| 25 | [Score a trajectory properly](weeks/Week-25-Score-a-trajectory-properly.md) | Your numbers match `evo` to three decimals on EuRoC. |
| 26 | [Run a real VIO system](weeks/Week-26-Run-a-real-VIO-system.md) | A table of five-run medians, made by one script. |
| 27 | [Is it honest in good light?](weeks/Week-27-Is-it-honest-in-good-light.md) | Coverage on three clean sequences. This is the reference for everything after. |
| 28 | [Turn the lights down](weeks/Week-28-Turn-the-lights-down.md) | The main figure of the study: does coverage fall before error explodes? |
| 29 | [Try to fix it cheaply](weeks/Week-29-Try-to-fix-it-cheaply.md) | A table: no fix, A, B, yours. It counts even if yours loses. |
| 30 | [Real darkness](weeks/Week-30-Real-darkness.md) | The Week 29 table repeated on real data. |
| 31 | [DriftCheck on the web](weeks/Week-31-DriftCheck-on-the-web.md) | Someone who does VIO uses it without asking you a question. |
| 32 | [Write it up and catch up](weeks/Week-32-Write-it-up-and-catch-up.md) | A PDF and a tagged release, with two outside opinions requested. |

## Data

| Source | Access and licence | Use |
| :--- | :--- | :--- |
| EuRoC MAV (see the paper) | See dataset page | The clean baseline. |
| TUM VI (see the paper) | See dataset page | Lighting trouble, handheld. |
| TartanAir (see the paper) | See dataset page | Simulated, with dark scenes and perfect ground truth. |
| [SubT-MRS](https://superodometry.com/datasets) | See dataset page | Real underground runs. Large, so take one or two sequences. |

## Tools

| Tool | Licence | Use |
| :--- | :--- | :--- |
| [OpenVINS](https://github.com/rpng/open_vins) | GPL-3.0 | Main system: a filter, so it carries a covariance |
| [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3) | GPL-3.0 | Accuracy reference |
| [evo](https://github.com/MichaelGrupp/evo) | GPL-3.0 | Cross-check your own metrics |
| [MAC-VO](https://github.com/MAC-VO/MAC-VO) | MIT | Learned covariance, if a GPU allows |

**Licence watch.** OpenVINS, ORB-SLAM3 and evo are GPL-3.0. The web tool should read their output files and not include their code.

## What could go wrong

| Risk | Plan |
| :--- | :--- |
| C++ builds swallow a week | Use Docker and give yourself two evenings. If ORB-SLAM3 fights back, drop it. OpenVINS is the one you need. |
| The maths feels heavy | Week 24 does everything in 2D first. |
| Someone publishes the same result | Report your measurements anyway and cite them. Replication on dark data is useful. |

## Code

All code for this build lives in one place and grows each week. Create `src/`, `configs/` and `tests/` here when you first need them. Website code goes in `platform/` at the top of the repository.
