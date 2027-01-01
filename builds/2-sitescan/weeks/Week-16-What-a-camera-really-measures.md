# Week 16: What a camera really measures

[SiteScan](../README.md) · [Reading list](../PAPERS.md) · [Roadmap](../../../ROADMAP.md)

**Goal.** Calibrate your phone and know how good the calibration is.

## Read

- [Zhang 2000, A flexible new technique for camera calibration](https://doi.org/10.1109/34.888718). Look for: the homography constraints on the intrinsics.

## Build

- [ ] Derive the pinhole model on paper, then project points with NumPy.
- [ ] Implement Zhang's linear step yourself. Compare with `cv2.calibrateCamera`.
- [ ] Calibrate with 20 chessboard photos. Lock focus and zoom.
- [ ] Repeat on another day and compare the intrinsics.
- [ ] Revisit Week 02: use a homography to flatten a drain wall into one panorama.

## Done when

Your intrinsics, OpenCV's and the repeat, side by side.

**Write down:** Reprojection error, and the focal length change between days.

**Short week (2 hours):** Calibrate with OpenCV only.

## Notes

Results, surprises, and links to commits go here.
