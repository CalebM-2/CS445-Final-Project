"""Run every experiment in order.

Usage (from the repo root):
    python run_all.py                  # run everything
    python run_all.py --only fourth    # run one group: main, window, within, rich, success, fourth
    python run_all.py --skip success   # skip one or more groups

Needs play_by_play_2016.csv.gz ... play_by_play_2025.csv.gz in data/
(download from https://github.com/nflverse/nflverse-data/releases/tag/pbp).
"""
import argparse, subprocess, sys, time
from pathlib import Path

DATA, RES = "data", "results"
PY = sys.executable

STEPS = [
    ("main",    "compare_models.py",     [DATA, RES]),
    ("main",    "make_chart.py",         [RES]),
    ("window",  "window_experiment.py",  [DATA, RES]),
    ("within",  "within_season.py",      [DATA, RES]),
    ("rich",    "build_features.py",     [DATA, DATA]),
    ("rich",    "rich_models.py",        [DATA, RES]),
    ("rich",    "gru_model.py",          [DATA, RES]),
    ("rich",    "make_rich_charts.py",   [RES]),
    ("success", "build_success.py",      [DATA]),
    ("success", "success_models.py",     [DATA, RES]),
    ("success", "make_success_charts.py", [RES]),
    ("fourth",  "build_fourth.py",       [DATA]),
    ("fourth",  "fourth_models.py",      [DATA, RES]),
    ("fourth",  "make_fourth_charts.py", [RES]),
]
# Groups that need data/features.parquet from the "rich" group.
NEEDS_FEATURES = {"success"}

def main():
    groups = sorted({g for g, _, _ in STEPS})
    ap = argparse.ArgumentParser(description="Run all NFL play prediction experiments.")
    ap.add_argument("--only", nargs="+", choices=groups, help="run only these groups")
    ap.add_argument("--skip", nargs="+", choices=groups, default=[], help="skip these groups")
    a = ap.parse_args()

    missing = [f"play_by_play_{y}.csv.gz" for y in range(2016, 2026)
               if not (Path(DATA) / f"play_by_play_{y}.csv.gz").exists()]
    if missing:
        sys.exit(f"Missing data files in {DATA}/: {', '.join(missing)}\n"
                 "Download them from https://github.com/nflverse/nflverse-data/releases/tag/pbp")
    Path(RES).mkdir(exist_ok=True)

    chosen = set(a.only or groups) - set(a.skip)
    if chosen & NEEDS_FEATURES and "rich" not in chosen and not (Path(DATA) / "features.parquet").exists():
        print("Note: adding 'rich' because play success needs data/features.parquet.")
        chosen.add("rich")
    todo = [s for s in STEPS if s[0] in chosen]

    t_all = time.time()
    for i, (group, script, args) in enumerate(todo, 1):
        print(f"\n=== [{i}/{len(todo)}] {group}: {script} ===", flush=True)
        t0 = time.time()
        r = subprocess.run([PY, str(Path("src") / script), *args])
        if r.returncode != 0:
            sys.exit(f"\n{script} failed (exit code {r.returncode}). Stopping.")
        print(f"--- done in {time.time() - t0:.0f}s", flush=True)
    print(f"\nAll done in {(time.time() - t_all) / 60:.1f} min. Results are in {RES}/.")

if __name__ == "__main__":
    main()
