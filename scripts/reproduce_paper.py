"""Redraw Figures 7 to 10 and check the paper results using the saved campaigns."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
GENERATED = ROOT / "generated"
SUMMARY = "paper-numbers-paper-cpu.json"


def expect(label, actual, expected):
    if actual != expected:
        raise ValueError(f"{label}: expected {expected}, got {actual}")


def check_rq1(data):
    boids = data["rq1"]["boids"]
    expect("validation loss below 1e-10", boids["validation_loss"]["parametric"] < 1e-10, True)
    errors = boids["position_rmse"]
    expect("untrained RMSE", round(errors["untrained"], 4), 0.0612)
    expect("DifField RMSE below 1e-5", errors["DifField"] < 1e-5, True)
    expect("initial snapshot regions", data["scr_snapshot"]["fixed-combined"]["regions"], 7)
    regions = data["rq1"]["regions"]
    expect("mean initial regions", round(regions["fixed-combined"]["regions"], 1), 6.8)
    learned = regions["parametric"]
    expect("mean learned regions", learned["regions"], 4)
    expect("static ARI", learned["static"]["ari"], 1)
    expect("moving ARI", round(learned["moving"]["ari"], 3), 0.982)


def check_rq2(data):
    for event, median in [("obstacle", 81), ("clear", 41), ("relocate", 38)]:
        result = data["channel"][event]
        expect(f"{event} recoveries", result["recovered"], 10)
        expect(f"{event} median rounds", result["median_rounds"], median)
    for method, ari in [("parametric", 1.0), ("fixed-combined", 0.865)]:
        expect(f"{method} final ARI", round(data["scr"][method]["ari_final"], 3), ari)
    expect("Boids device runs", data["boids_devices"]["parametric/sync"]["runs"], 20)
    snapshots = data["rq2_snapshots"]
    expect("channel rounds", snapshots["channel"]["rounds"], [99, 102, 173])
    expect("region rounds", snapshots["regions"]["rounds"], [31, 34, 61])


def rollout_times(device):
    path = GENERATED / "results" / f"channel_scaling_multi_{device}" / "raw_runs.csv"
    trials = {
        (n, k): {} for n in (1000, 2000, 4000, 8000, 16000, 32000) for k in (4, 8, 12, 16, 32)
    }
    with path.open(newline="") as stream:
        for line, row in enumerate(csv.DictReader(stream), 2):
            label = f"{path}:{line}"
            pair = int(row["num_nodes"]), int(row["k_neighbors"])
            seed = int(row["seed"])
            expect(f"{label} device", row["device"], device)
            expect(f"{label} rounds", int(row["rounds"]), 100)
            expect(f"{label} status", row["status"], "ok")
            if pair not in trials or seed in trials[pair]:
                raise ValueError(f"{label}: unexpected or duplicate trial {pair}, seed {seed}")
            seconds = float(row["time_seconds"])
            if not math.isfinite(seconds) or seconds <= 0:
                raise ValueError(f"{label}: invalid duration {seconds}")
            trials[pair][seed] = seconds
    for pair, times in trials.items():
        expect(f"{device} {pair} seeds", sorted(times), list(range(101, 133)))
    return {pair: fmean(times.values()) for pair, times in trials.items()}


def check_rq3(data):
    rq3 = data["rq3"]
    cpu, gpu = rollout_times("cpu"), rollout_times("cuda")
    for n, k in cpu:
        key = f"N{n}-k{k}"
        speedup = cpu[n, k] / gpu[n, k]
        if not math.isclose(speedup, rq3["speedup"][key]):
            raise ValueError(f"{key}: speedup differs from raw timings ({speedup})")
        if k == 32:
            for backend, times in [("cpu", cpu), ("gpu", gpu)]:
                if not math.isclose(times[n, k], rq3[f"{backend}_seconds"][f"N{n}"]):
                    raise ValueError(f"{key}: {backend} mean differs from raw timings")


CHECKS = {"rq1": check_rq1, "rq2": check_rq2, "rq3": check_rq3}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", choices=["all", *CHECKS], help="Check saved data without plotting"
    )
    parser.add_argument("--summary", type=Path, help="Summary for --check (default: bundled JSON)")
    parser.add_argument(
        "--out", type=Path, help="Output directory (default: generated/reproduced-figures)"
    )
    args = parser.parse_args()
    if args.summary and not args.check:
        parser.error("--summary requires --check")
    if args.check and args.out:
        parser.error("--out is only used when redrawing figures")

    try:
        if args.check:
            path = args.summary or GENERATED / "seams" / SUMMARY
            print(f"Checking {path}")
            data = json.loads(path.read_text())
        else:
            sys.path.insert(0, str(ROOT))
            from examples.seams.paper_figures import paper_figures

            out = args.out or GENERATED / "reproduced-figures"
            data = paper_figures(figures=out, numbers_path=out / SUMMARY)

        for name, check in CHECKS.items():
            if args.check in (None, "all", name):
                check(data)
                print(f"{name.upper()} checks passed")
    except (OSError, KeyError, ValueError, AssertionError) as error:
        parser.exit(1, f"Reproduction failed: {error}\n")


if __name__ == "__main__":
    main()
