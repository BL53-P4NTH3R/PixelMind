# How to keep going

The last run stopped after Week 07. The plan below is built for weeks that go badly, because some will.

## The week

Plan for 8 hours. It runs beside the robotics roadmap, so it has to stay small.

| When | Time | What |
| :--- | :--- | :--- |
| Session 1 | 2 h | Read. Write the paper note. |
| Sessions 2 and 3 | 2 h each | Build. |
| Session 4 | 1.5 h | Measure, and check "Done when". |
| Session 5 | 30 min | Log, commit, and read next week's page. |

Choose the days yourself and put them in your calendar.

## The rules

1. **Never miss twice.** One empty week is fine. After one, do the short version of the next week, whatever else is happening.
2. **Every week has a 2-hour version.** It counts in full. It is printed on each week's page.
3. **Log every week, including bad ones.** "0 hours, exams" is a valid entry.
4. **Behind? Move the dates, not the finish line.** Run `python tools/pm.py shift 1`. Do not do two weeks in one.
5. **Cut scope before you cut quality.** Each build ends with a catch-up week. Anything unfinished there is cut, and written down as cut.
6. **One build at a time.** New ideas go in the list at the bottom of this page.
7. **Something public after every build.** A link, a video or an article.

## The commands

```bash
python tools/pm.py now                       # what to do this week
python tools/pm.py log 6.5 "Labelled 120 photos. Two classes overlap."
python tools/pm.py done 8                    # tick a week and update the tables
python tools/pm.py shift 1                   # move every unfinished week by one
python tools/pm.py status                    # progress, hours, weeks logged
```

`log`, `done` and `shift` only edit files. Commit and push yourself, so that the history stays yours.

## When to stop and think

At the end of each build, copy [the review template](templates/build-review.md) to `REVIEW.md` in that build. Ask honestly whether the next build is still the right one. Swapping two builds is fine. Starting again from zero is not.

## Ideas for later

-
