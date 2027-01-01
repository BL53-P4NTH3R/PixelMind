# Roadmap

Weeks 01 to 07 built the foundations. Weeks 08 to 52 are six builds. Each one solves a real problem, answers one research question and adds a module to **one website**, so the year ends with a product and not with 45 folders.

```text
 1 DrainSight   find the blockage        ─┐
 2 SiteScan     measure the place         │
 3 DriftCheck   know when you are lost    ├─►  one platform  ─►  6 Field Pilot
 4 RoverEyes    put it on the rover       │     (platform/)       one real site
 5 SortArm      sort what comes out      ─┘
```

## The builds

| Build | Weeks | The question it answers |
| :--- | :--- | :--- |
| [1. DrainSight](builds/1-drainsight/README.md) | 08-15 | A detector trained on public culvert and litter images from other countries: how much does it lose on open drains here, and how many local labels win that back? |
| [2. SiteScan](builds/2-sitescan/README.md) | 16-23 | For phone video of low-texture concrete, how does measurement error change with a printed marker, with lighting, and between classical SfM and feed-forward models? |
| [3. DriftCheck](builds/3-driftcheck/README.md) | 24-32 | As light falls, does a VIO filter's reported covariance still match its true error? If not, can a simple image-quality signal correct it? |
| [4. RoverEyes](builds/4-rovereyes/README.md) | 33-40 | When the rover may turn back to look again at uncertain detections, how many more real defects does it find per metre driven, and what does on-board inference cost in accuracy and speed? |
| [5. SortArm](builds/5-sortarm/README.md) | 41-46 | In clutter, does a fine-tuned waste segmenter lead to more successful picks than a text-prompted one, or does grasping fail first either way? |
| [6. Field Pilot](builds/6-field-pilot/README.md) | 47-52 | Compared with the person's usual inspection, what does the system find, miss and wrongly flag, and would they use it again? |

## How it fits with the robotics roadmap

The [robotics learning journey](https://github.com/BL53-P4NTH3R/robotics-learning-journey) has a planned start of 16 November 2026, so its week numbers and these match on the calendar. That roadmap teaches ROS 2, kinematics and control. This one teaches vision. Do not study a topic twice: calibration (week 22 there) is done here in Week 16, and SLAM (31-36 there) is done here in Weeks 24 to 32. Count the work once.

Its own budget is 15 to 20 hours a week. If both do not fit, cut hours there first and keep one of the two moving every week.

## The platform

One Next.js and FastAPI application in `platform/`, started in Week 12.

| Module | Arrives | What a visitor does |
| :--- | :--- | :--- |
| Detect | Week 12 | Uploads a drain photo or clip and gets findings |
| Measure | Week 22 | Measures a 3D scene in the browser |
| Trust | Week 31 | Checks whether a trajectory's confidence is honest |
| Inspect | Week 37 | Opens a rover inspection: map, route, findings |
| Sort | Week 46 | Replays sorting attempts |
| Report | Week 49 | Approves and downloads an inspection report |

AUTO-DIR's operator app stays offline-first. The platform is the separate sync service that its design notes leave for later.

## All weeks

<!-- pm:table -->
| | Week | Starts | Build | Work |
| :--- | :--- | :--- | :--- | :--- |
| ✅ | 01 | 2025-26 | Foundations | [Basic Image Processing](Week-01-Basic-Image-Processing/) |
| ✅ | 02 | 2025-26 | Foundations | [Feature Detection and Matching](Week-02-Feature-Detection-Matching/) |
| ✅ | 03 | 2025-26 | Foundations | [Contour Detection and Shape Recognition](Week-03-Contour-Detection-Shape-Recognition/) |
| ✅ | 04 | 2025-26 | Foundations | [Color Segmentation and Tracking](Week-04-Color-Segmentation-Tracking/) |
| ✅ | 05 | 2025-26 | Foundations | [Face Detection with Haar Cascades](Week-05-Face-Detection-Haar-Cascades/) |
| ✅ | 06 | 2025-26 | Foundations | [CNN Image Classification (MNIST)](Week-06-CNN-Image-Classification/) |
| ✅ | 07 | 2025-26 | Foundations | [Transfer Learning Web App (102 flowers)](Week-07-Transfer-Learning-Web-App/) |
| ⬜ | 08 | 04 Jan 2027 | DrainSight | [See the problem and collect real drains](builds/1-drainsight/weeks/Week-08-See-the-problem-and-collect-real-drains.md) |
| ⬜ | 09 | 11 Jan 2027 | DrainSight | [Labels and a first detector](builds/1-drainsight/weeks/Week-09-Labels-and-a-first-detector.md) |
| ⬜ | 10 | 18 Jan 2027 | DrainSight | [Find out why it fails](builds/1-drainsight/weeks/Week-10-Find-out-why-it-fails.md) |
| ⬜ | 11 | 25 Jan 2027 | DrainSight | [From boxes to area blocked](builds/1-drainsight/weeks/Week-11-From-boxes-to-area-blocked.md) |
| ⬜ | 12 | 01 Feb 2027 | DrainSight | [Platform v0 goes live](builds/1-drainsight/weeks/Week-12-Platform-v0-goes-live.md) |
| ⬜ | 13 | 08 Feb 2027 | DrainSight | [The domain gap experiment](builds/1-drainsight/weeks/Week-13-The-domain-gap-experiment.md) |
| ⬜ | 14 | 15 Feb 2027 | DrainSight | [Video, counting and a report](builds/1-drainsight/weeks/Week-14-Video-counting-and-a-report.md) |
| ⬜ | 15 | 22 Feb 2027 | DrainSight | [Ship DrainSight and catch up](builds/1-drainsight/weeks/Week-15-Ship-DrainSight-and-catch-up.md) |
| ⬜ | 16 | 01 Mar 2027 | SiteScan | [What a camera really measures](builds/2-sitescan/weeks/Week-16-What-a-camera-really-measures.md) |
| ⬜ | 17 | 08 Mar 2027 | SiteScan | [Metric scale from a printed tag](builds/2-sitescan/weeks/Week-17-Metric-scale-from-a-printed-tag.md) |
| ⬜ | 18 | 15 Mar 2027 | SiteScan | [Two views, by hand](builds/2-sitescan/weeks/Week-18-Two-views-by-hand.md) |
| ⬜ | 19 | 22 Mar 2027 | SiteScan | [A pipeline you can trust](builds/2-sitescan/weeks/Week-19-A-pipeline-you-can-trust.md) |
| ⬜ | 20 | 29 Mar 2027 | SiteScan | [Classical against feed-forward](builds/2-sitescan/weeks/Week-20-Classical-against-feed-forward.md) |
| ⬜ | 21 | 05 Apr 2027 | SiteScan | [Splats and surfaces](builds/2-sitescan/weeks/Week-21-Splats-and-surfaces.md) |
| ⬜ | 22 | 12 Apr 2027 | SiteScan | [Measure in the browser](builds/2-sitescan/weeks/Week-22-Measure-in-the-browser.md) |
| ⬜ | 23 | 19 Apr 2027 | SiteScan | [Ship SiteScan and catch up](builds/2-sitescan/weeks/Week-23-Ship-SiteScan-and-catch-up.md) |
| ⬜ | 24 | 26 Apr 2027 | DriftCheck | [Uncertainty, in two dimensions](builds/3-driftcheck/weeks/Week-24-Uncertainty-in-two-dimensions.md) |
| ⬜ | 25 | 03 May 2027 | DriftCheck | [Score a trajectory properly](builds/3-driftcheck/weeks/Week-25-Score-a-trajectory-properly.md) |
| ⬜ | 26 | 10 May 2027 | DriftCheck | [Run a real VIO system](builds/3-driftcheck/weeks/Week-26-Run-a-real-VIO-system.md) |
| ⬜ | 27 | 17 May 2027 | DriftCheck | [Is it honest in good light?](builds/3-driftcheck/weeks/Week-27-Is-it-honest-in-good-light.md) |
| ⬜ | 28 | 24 May 2027 | DriftCheck | [Turn the lights down](builds/3-driftcheck/weeks/Week-28-Turn-the-lights-down.md) |
| ⬜ | 29 | 31 May 2027 | DriftCheck | [Try to fix it cheaply](builds/3-driftcheck/weeks/Week-29-Try-to-fix-it-cheaply.md) |
| ⬜ | 30 | 07 Jun 2027 | DriftCheck | [Real darkness](builds/3-driftcheck/weeks/Week-30-Real-darkness.md) |
| ⬜ | 31 | 14 Jun 2027 | DriftCheck | [DriftCheck on the web](builds/3-driftcheck/weeks/Week-31-DriftCheck-on-the-web.md) |
| ⬜ | 32 | 21 Jun 2027 | DriftCheck | [Write it up and catch up](builds/3-driftcheck/weeks/Week-32-Write-it-up-and-catch-up.md) |
| ⬜ | 33 | 28 Jun 2027 | RoverEyes | [Put a camera on AUTO-DIR](builds/4-rovereyes/weeks/Week-33-Put-a-camera-on-AUTO-DIR.md) |
| ⬜ | 34 | 05 Jul 2027 | RoverEyes | [A drain to drive through](builds/4-rovereyes/weeks/Week-34-A-drain-to-drive-through.md) |
| ⬜ | 35 | 12 Jul 2027 | RoverEyes | [Detector as a ROS 2 node](builds/4-rovereyes/weeks/Week-35-Detector-as-a-ROS-2-node.md) |
| ⬜ | 36 | 19 Jul 2027 | RoverEyes | [Pin findings to the map](builds/4-rovereyes/weeks/Week-36-Pin-findings-to-the-map.md) |
| ⬜ | 37 | 26 Jul 2027 | RoverEyes | [From rover to website](builds/4-rovereyes/weeks/Week-37-From-rover-to-website.md) |
| ⬜ | 38 | 02 Aug 2027 | RoverEyes | [Small enough for the Pi](builds/4-rovereyes/weeks/Week-38-Small-enough-for-the-Pi.md) |
| ⬜ | 39 | 09 Aug 2027 | RoverEyes | [Look again when unsure](builds/4-rovereyes/weeks/Week-39-Look-again-when-unsure.md) |
| ⬜ | 40 | 16 Aug 2027 | RoverEyes | [Ship RoverEyes and catch up](builds/4-rovereyes/weeks/Week-40-Ship-RoverEyes-and-catch-up.md) |
| ⬜ | 41 | 23 Aug 2027 | SortArm | [An arm that picks one block](builds/5-sortarm/weeks/Week-41-An-arm-that-picks-one-block.md) |
| ⬜ | 42 | 30 Aug 2027 | SortArm | [See waste in a pile](builds/5-sortarm/weeks/Week-42-See-waste-in-a-pile.md) |
| ⬜ | 43 | 06 Sep 2027 | SortArm | [Where to grip](builds/5-sortarm/weeks/Week-43-Where-to-grip.md) |
| ⬜ | 44 | 13 Sep 2027 | SortArm | [The whole chain](builds/5-sortarm/weeks/Week-44-The-whole-chain.md) |
| ⬜ | 45 | 20 Sep 2027 | SortArm | [Learn it from examples](builds/5-sortarm/weeks/Week-45-Learn-it-from-examples.md) |
| ⬜ | 46 | 27 Sep 2027 | SortArm | [Ship SortArm and catch up](builds/5-sortarm/weeks/Week-46-Ship-SortArm-and-catch-up.md) |
| ⬜ | 47 | 04 Oct 2027 | Field Pilot | [Listen first](builds/6-field-pilot/weeks/Week-47-Listen-first.md) |
| ⬜ | 48 | 11 Oct 2027 | Field Pilot | [Make it dependable](builds/6-field-pilot/weeks/Week-48-Make-it-dependable.md) |
| ⬜ | 49 | 18 Oct 2027 | Field Pilot | [Reports people can sign](builds/6-field-pilot/weeks/Week-49-Reports-people-can-sign.md) |
| ⬜ | 50 | 25 Oct 2027 | Field Pilot | [The field trial](builds/6-field-pilot/weeks/Week-50-The-field-trial.md) |
| ⬜ | 51 | 01 Nov 2027 | Field Pilot | [Write the paper](builds/6-field-pilot/weeks/Week-51-Write-the-paper.md) |
| ⬜ | 52 | 08 Nov 2027 | Field Pilot | [Close the loop](builds/6-field-pilot/weeks/Week-52-Close-the-loop.md) |
<!-- /pm:table -->

Dates are a guide. `python tools/pm.py shift 1` moves every unfinished week.

See also: [how to keep going](HABIT.md), [the log](LOG.md), [where the original topics went](docs/old-topics.md), [review of Weeks 01 to 07](docs/foundations-review.md).
