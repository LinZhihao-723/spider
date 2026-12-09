#!/usr/bin/env python3
"""Summarizes bench-latency driver CSVs.

usage: summarize.py [--diff A B] csv...

Prints per (flag, metric, mode, k) cell the median, p10 and p90 of M1/M2/M3 in ms over valid
measured rows, pooled over stacks. With --diff A B (flag values, e.g. false true), also prints the
difference of medians B - A with a 95% CI from a two-level bootstrap (stacks, then iterations).
"""
import csv, random, statistics, sys
from collections import defaultdict


def pct(v, p):
    v = sorted(v)
    i = (len(v) - 1) * p
    lo = int(i)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (i - lo)


def load(paths):
    cells = defaultdict(lambda: defaultdict(list))  # (metric,mode,k) -> (flag,stack) -> rows
    for p in paths:
        for r in csv.DictReader(open(p)):
            if r["phase"] != "measure" or r["valid"] != "1":
                continue
            cells[(r["metric"], r["mode"], int(r["k"]))][(r["flag"], r["stack"])].append(r)
    return cells


def col(metric):
    return "m1_us" if metric == "m1" else "m2_us"


def boot_median(stacks, rng):
    pick = [rng.choice(stacks) for _ in stacks]
    vals = []
    for s in pick:
        vals.extend(rng.choice(s) for _ in s)
    return statistics.median(vals)


def main():
    args = sys.argv[1:]
    diff = None
    if args and args[0] == "--diff":
        diff = (args[1], args[2])
        args = args[3:]
    cells = load(args)
    for (metric, mode, k), by in sorted(cells.items()):
        for flag in sorted({f for f, _ in by}):
            for name in (col(metric), "m3_us"):
                v = [float(r[name]) / 1000 for (f, _), rows in by.items() if f == flag for r in rows]
                if name == "m3_us" and metric == "m2":
                    continue
                n_st = sum(1 for (f, _) in by if f == flag)
                print(f"{metric} {mode:3} k={k:<3} flag={flag:5} {name[:2]} n={len(v):4} stacks={n_st} "
                      f"median={statistics.median(v):8.3f} p10={pct(v, .1):8.3f} p90={pct(v, .9):8.3f} ms")
        if diff:
            for name in (col(metric), "m3_us"):
                if name == "m3_us" and metric == "m2":
                    continue
                s = {}
                for flag in diff:
                    s[flag] = [[float(r[name]) / 1000 for r in rows] for (f, _), rows in by.items() if f == flag]
                if not all(s.values()):
                    continue
                rng = random.Random(1)
                d = sorted(boot_median(s[diff[1]], rng) - boot_median(s[diff[0]], rng) for _ in range(2000))
                point = statistics.median([x for st in s[diff[1]] for x in st]) - statistics.median([x for st in s[diff[0]] for x in st])
                print(f"  DIFF {metric} {mode} k={k} {name[:2]} ({diff[1]}-{diff[0]}) = {point:+.3f} ms "
                      f"95% CI [{d[50]:+.3f}, {d[1949]:+.3f}]")


main()
