"""Build the four benchmark datasets and their undamped Newton divergence suites."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
COUNTS = {14: (10000, 500), 118: (10000, 500), 300: (15000, 1000), 1354: (40000, 5000)}
VERSION = "strict10_grid20_n1_200_manuscript"


def sdk_workdir():
    """NICSLU looks for its license in the current working directory."""
    sdk = os.environ.get("NICSLU_ROOT")
    return (Path(sdk).resolve() / "license") if sdk else Path.cwd()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_divergence(binary, cases, root, system):
    path = root / f"IEEE_{system}" / "nr_divergence.csv"
    if not path.exists():
        subprocess.run([binary, "--divergence", str(system), cases, root],
                       cwd=sdk_workdir(), check=True)
    with path.open(newline="") as stream:
        rows = csv.reader(stream)
        if next(rows, None) != ["sample", "bus", "p", "q", "a0", "v0", "at", "vt"]:
            raise ValueError(f"Unexpected header in {path}")
        count = 0
        for row in rows:
            if len(row) != 8 or (int(row[0]), int(row[1])) != divmod(count, system):
                raise ValueError(f"Unexpected sample or bus order in {path}")
            count += 1
        if count != 100 * system:
            raise ValueError(f"Expected 100 complete divergence cases in {path}")
    print(f"IEEE {system}: 100 N-R divergence cases in {path}", flush=True)
    return sha256(path)


def verify(root, system):
    subprocess.run([sys.executable, str(HERE / "verify_strict_dataset.py"),
                    "--root", root, "--system", str(system)], check=True)


def ensure_base(binary, cases, root, system):
    folder = root / f"IEEE_{system}"
    if (folder / "COMPLETE.json").exists():
        verify(root, system)
        return
    train, val = COUNTS[system]
    # Publish the completion marker last. A failed generator never exposes a partial state.csv.
    with tempfile.TemporaryDirectory(prefix=f".build-{system}-", dir=root) as temp:
        subprocess.run([binary, str(system), cases, temp, str(train), str(val), "20", "10", "200"],
                       cwd=sdk_workdir(), check=True)
        verify(Path(temp), system)
        generated = Path(temp) / folder.name
        if not folder.exists():
            generated.rename(folder)
            return
        # A divergence-only run may already have created this folder. Identical
        # files can also remain if publication was interrupted before COMPLETE.json.
        files = sorted(generated.iterdir(), key=lambda item: item.name == "COMPLETE.json")
        for item in files:
            target = folder / item.name
            if target.exists() and sha256(target) != sha256(item):
                raise FileExistsError(f"Different dataset file already exists at {target}")
        for item in files:
            target = folder / item.name
            if not target.exists():
                item.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--systems", nargs="+", type=int, choices=COUNTS, default=list(COUNTS))
    parser.add_argument("--binary", type=Path, default=HERE / "DATA_Inproved")
    parser.add_argument("--cases", type=Path, default=HERE / "cases")
    parser.add_argument("--output", type=Path, default=HERE.parent / "Data")
    parser.add_argument("--divergence-only", action="store_true",
                        help="Generate the 100 divergence cases for each selected system.")
    args = parser.parse_args()
    binary, cases, root = (p.resolve() for p in (args.binary, args.cases, args.output))
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".generation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = root / "DATASET_RULES.json"
        rules = json.loads(manifest.read_text()) if manifest.exists() else {
            "version": VERSION, "id": "d_infty <= 0.1", "ood": "0.1 < d_infty <= 0.2",
            "training_topologies": [0], "q_limits_enforced": False, "systems": {}}
        if not args.divergence_only and rules["version"] != VERSION:
            raise ValueError("The release uses 200 N-1 cases per system. Choose a fresh output directory.")
        for system in args.systems:
            if not args.divergence_only:
                ensure_base(binary, cases, root, system)
            digest = ensure_divergence(binary, cases, root, system)
            if not args.divergence_only:
                folder = root / f"IEEE_{system}"
                rules["systems"][str(system)] = {
                    "state_sha256": sha256(folder / "state.csv"), "nr_divergence_sha256": digest,
                    "complete": json.loads((folder / "COMPLETE.json").read_text()),
                    "verification": json.loads((folder / "verification.json").read_text())}
                temporary = manifest.with_suffix(".tmp")
                temporary.write_text(json.dumps(rules, indent=2))
                temporary.replace(manifest)


if __name__ == "__main__":
    main()
