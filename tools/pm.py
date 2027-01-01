#!/usr/bin/env python3
"""PixelMind progress tracker. Python standard library only.

  now                 show this week's page in short
  log HOURS "TEXT"    add a line to LOG.md (--week N for another week)
  done N              tick week N (undo N to untick)
  shift N             move every unfinished week by N weeks (negative moves back)
  status              progress, hours and weeks logged
"""
import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLAN = ROOT / "plan.json"
LOG = ROOT / "LOG.md"
ENTRY = re.compile(r"^\| (\d{4}-\d\d-\d\d) \| (\d\d) \| ([\d.]+) \| (.*) \|$")


def load():
    return json.loads(PLAN.read_text(encoding="utf-8"))


def entries():
    lines = LOG.read_text(encoding="utf-8").splitlines()
    return [m.groups() for m in map(ENTRY.match, lines) if m]


def current(plan):
    return next((w for w in plan["weeks"] if not w["done"]), None)


def find(plan, number):
    for w in plan["weeks"]:
        if w["week"] == number:
            return w
    sys.exit(f"There is no week {number}.")


def put(name, tag, text):
    """Replace the text between two markers in a Markdown file."""
    path = ROOT / name
    body = path.read_text(encoding="utf-8")
    a, b = f"<!-- pm:{tag} -->", f"<!-- /pm:{tag} -->"
    if a not in body or b not in body:
        sys.exit(f"{name} has lost its {a} markers. Put them back and try again.")
    head, rest = body.split(a, 1)
    path.write_text(f"{head}{a}\n{text}\n{b}{rest.split(b, 1)[1]}", encoding="utf-8")


def summary(plan):
    weeks, logged = plan["weeks"], entries()
    finished, cur = sum(w["done"] for w in weeks), current(plan)
    bar = "█" * round(20 * finished / len(weeks))
    out = [f"`{bar:░<20}` **{finished} of {len(weeks)} weeks**", ""]
    if cur:
        out.append(f"**Now:** [Week {cur['week']:02d}, {cur['title']}]({cur['path']}) ({cur['build']})")
    else:
        out.append("**Finished.**")
    hours = sum(float(e[2]) for e in logged)
    out += ["", f"**Logged since January 2027:** {hours:g} hours, {len({e[1] for e in logged})} weeks"]
    return "\n".join(out)


def save(plan):
    PLAN.write_text(json.dumps(plan, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    refresh(plan)


def refresh(plan):
    rows = ["| | Week | Starts | Build | Work |", "| :--- | :--- | :--- | :--- | :--- |"]
    for w in plan["weeks"]:
        day = dt.date.fromisoformat(w["date"]).strftime("%d %b %Y") if w["date"] else "2025-26"
        rows.append(f"| {'✅' if w['done'] else '⬜'} | {w['week']:02d} | {day} | {w['build']} | [{w['title']}]({w['path']}) |")
    put("ROADMAP.md", "table", "\n".join(rows))
    put("README.md", "summary", summary(plan))


def section(text, title):
    m = re.search(rf"^## {title}\n(.*?)(?=^## |\Z)", text, re.S | re.M)
    return m.group(1).strip() if m else ""


def now(plan):
    w = current(plan)
    if not w:
        return print("All 52 weeks are done.")
    text = (ROOT / w["path"]).read_text(encoding="utf-8")
    print(f"Week {w['week']:02d}: {w['title']}  ({w['build']})\n{w['path']}\n")
    late = (dt.date.today() - dt.date.fromisoformat(w["date"])).days // 7
    if late > 0:
        print(f"{late} week(s) past its start week. `shift {late}` moves the dates.\n")
    print(section(text, "Build") + "\n\nDone when: " + section(text, "Done when"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    s.add_parser("now")
    s.add_parser("status")
    s.add_parser("refresh")
    x = s.add_parser("log")
    x.add_argument("hours", type=float)
    x.add_argument("text")
    x.add_argument("--week", type=int)
    for name in ("done", "undo", "shift"):
        s.add_parser(name).add_argument("n", type=int)
    a = p.parse_args()
    plan = load()

    if a.cmd == "now":
        now(plan)
    elif a.cmd == "status":
        print(re.sub(r"\[(.*?)\]\(.*?\)", r"\1", summary(plan)).replace("*", "").replace("`", ""))
    elif a.cmd == "refresh":
        refresh(plan)
    elif a.cmd == "log":
        if not 0 <= a.hours <= 168:
            sys.exit("Hours must be between 0 and 168.")
        w = find(plan, a.week) if a.week else (current(plan) or plan["weeks"][-1])
        text = " ".join(a.text.split()).replace("|", "/")
        with LOG.open("a", encoding="utf-8") as f:
            f.write(f"| {dt.date.today()} | {w['week']:02d} | {a.hours:g} | {text} |\n")
        refresh(plan)
        print(f"Logged {a.hours:g} hours for week {w['week']:02d}.")
    elif a.cmd in ("done", "undo"):
        w = find(plan, a.n)
        w["done"] = a.cmd == "done"
        save(plan)
        print(f"Week {a.n:02d} is {'done' if w['done'] else 'open again'}.")
    elif a.cmd == "shift":
        for w in plan["weeks"]:
            if not w["done"] and w["date"]:
                w["date"] = (dt.date.fromisoformat(w["date"]) + dt.timedelta(weeks=a.n)).isoformat()
        save(plan)
        print(f"Moved every unfinished week by {a.n}.")


if __name__ == "__main__":
    main()
