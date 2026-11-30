"""Run the TSAC probe, training, and evaluation phases for the benchmark systems."""
import argparse
import fcntl
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SYSTEMS = (14, 118, 300, 1354)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--systems", nargs="+", type=int, choices=SYSTEMS, default=SYSTEMS)
    parser.add_argument("--data-root", type=Path, default=ROOT / "Data")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "Results")
    args = parser.parse_args()
    data, results = args.data_root.resolve(), args.run_dir.resolve()
    results.mkdir(parents=True, exist_ok=True)
    with (results / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for system in args.systems:
            complete = json.loads((data / f"IEEE_{system}" / "COMPLETE.json").read_text())
            if complete["n1_test"] != 200:
                raise ValueError(f"Expected 200 N-1 cases for system {system}")
            out = results / "RJMNC" / f"IEEE_{system}"
            out.mkdir(parents=True, exist_ok=True)
            for phase in ("probe", "train", "test"):
                if phase == "probe" and (out / "benchmark.json").is_file():
                    continue
                args_for_phase = [sys.executable, str(ROOT / "run.py"), "--system", str(system),
                                  "--phase", phase, "--data-root", str(data), "--run-dir", str(results),
                                  "--epochs", str(1000 if system == 1354 else 300), "--no-time-budget"]
                print(f"IEEE {system}: {phase} ({out / (phase + '.log')})", flush=True)
                with (out / f"{phase}.log").open("a") as log:
                    subprocess.run(args_for_phase, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()
