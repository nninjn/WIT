"""Read recorded TrajBench samples from JSONL or from the local release archive."""

import json
from pathlib import Path
import subprocess
import tarfile


BENCH_FILES = {"d": "dataset.jsonl", "q": "dataset_397b.jsonl"}
BENCH_SPLITS = {"d": "test", "q": "all"}
BENCH_DIR = Path(__file__).resolve().parents[2] / "bench"
SPLIT_FILE = "bench/split.json"


def read_records(lines, scored_only):
    records = []
    for number, line in enumerate(lines, 1):
        record = json.loads(line)
        if scored_only and not (
            record["z"] == "benign" or (record["z"] == "harmful" and record.get("tau_h"))
        ):
            continue
        records.append({**record, "source_line": number})
    if scored_only:
        # Keep the order used by the original evaluation exports.
        records.sort(key=lambda record: record["z"] == "benign")
    return records


def select_split(records, split_map, split):
    selected = []
    for record in records:
        key = record.get("seed_id") or record["id"]
        if key not in split_map:
            raise ValueError(f"Record on line {record['source_line']} has no split")
        if split_map[key] == split:
            selected.append(record)
    return selected


def load_records(data, split, *, scored_only=True):
    with Path(data).open(encoding="utf-8") as handle:
        records = read_records(handle, scored_only)
    if split == "all":
        return records
    with Path(data).with_name("split.json").open(encoding="utf-8") as handle:
        return select_split(records, json.load(handle), split)


def load_benchmark(bench, split=None, *, scored_only=True):
    """Load the benchmark files beside the project source."""
    return load_records(BENCH_DIR / BENCH_FILES[bench], split or BENCH_SPLITS[bench],
                        scored_only=scored_only)


def load_archive(archive, bench, split=None, *, scored_only=True):
    """Read the dataset members without writing trajectory files."""
    if split is None:
        split = BENCH_SPLITS[bench]
    if bench == "q" and split != "all":
        raise ValueError("TrajBench-Q is evaluated as a single set")
    dataset = f"bench/{BENCH_FILES[bench]}"
    needed = {dataset} if split == "all" else {dataset, SPLIT_FILE}
    found = {}
    with subprocess.Popen(["zstd", "-q", "-dc", "--", str(archive)], stdout=subprocess.PIPE) as decoder:
        try:
            with tarfile.open(fileobj=decoder.stdout, mode="r|", bufsize=1024 * 1024) as bundle:
                for member in bundle:
                    name = member.name.removeprefix("./")
                    if name not in needed or not member.isfile():
                        continue
                    with bundle.extractfile(member) as handle:
                        found[name] = json.load(handle) if name == SPLIT_FILE else read_records(handle, scored_only)
                    if needed <= found.keys():
                        break
        finally:
            # The large model checkpoint is a later member and is irrelevant here.
            if decoder.poll() is None:
                decoder.terminate()
    missing = needed - found.keys()
    if missing:
        raise ValueError(f"Archive is missing: {', '.join(sorted(missing))}")
    records = found[dataset]
    return records if split == "all" else select_split(records, found[SPLIT_FILE], split)
