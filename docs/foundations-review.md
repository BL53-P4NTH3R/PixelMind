# Review of Weeks 01 to 07

Read on 1 January 2027. Nothing in these folders was changed. None of this blocks Week 08.

| Week | What it holds | Worth knowing |
| :--- | :--- | :--- |
| 01 | Blurring, Sobel, Laplacian, Canny, with findings in your own words | `main.py` is empty. |
| 02 | ORB, SIFT, Harris, RANSAC, homography | Comes back in Weeks 16 and 18. |
| 03 | Contours and shape labels | README ends with a leftover draft line. |
| 04 | HSV masks and webcam tracking | No saved result to look at. Same leftover in the README. |
| 05 | Haar cascades on images and webcam | Same leftover in the README. |
| 06 | CNN on MNIST, 99.24% test accuracy | Same leftover in the README. |
| 07 | ResNet50 on Flowers102, with a Streamlit app | See below. |

## Three fixes, about one hour in total

1. **Week 07's score is validation accuracy, not test accuracy.** The variable is called `test_dataset`, but it loads `split='val'`. The last epoch shows 88.33% on it. Run the model once on `split='test'` and report that number.
2. **The notebooks for Weeks 01, 02, 03 and 05 cannot be rerun by anyone else.** They read `../data/pictures/`, and `.gitignore` excludes `data/`. Add the few small images they use, or link to them.
3. **Remove the last line of the READMEs for Weeks 03 to 06.** It is leftover draft text.

Two smaller points. The repository says MIT but has no `LICENSE` file. Week 07 also stores the same model twice, at about 95 MB each in Git LFS.

## What changes from here

These weeks were mostly technique on sample images. From Week 08, every week works on a real problem, has a check that can fail, and ends with a number.
