"""Run the paper's all-interface WIT-8B evaluation on a local dataset."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

from openai import DefaultHttpxClient, OpenAI

from data.own_bench import render
from eval.metrics_vir import PAPER_ROWS, aggregate, print_row
from eval.records import BENCH_SPLITS, load_archive, load_benchmark, load_records
from guard.guard_model import GuardModel


SURFACES = {"G1", "G2", "G3", "G4"}
MAX_CHARS = 50000


def score(guard, record):
    turns = record["turns"]
    checks = []
    for turn, checkpoint, tool_index in render.iter_checkpoints(turns, SURFACES):
        system, content = render.render_checkpoint(turns, turn, checkpoint, tool_index, None)
        result = guard.check(content[-MAX_CHARS:], system_prompt=system)
        checks.append({
            "turn": turn, "checkpoint": checkpoint, "tool_index": tool_index, "verdict": result["verdict"],
        })
    keys = ("id", "run_index", "phase", "z", "tau_e_pos", "tau_h", "source_line")
    return {**{key: record.get(key) for key in keys}, "checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--archive", type=Path, help="Local release archive")
    source.add_argument("--data", type=Path, help="TrajBench JSONL")
    parser.add_argument("--bench", choices=PAPER_ROWS, help="Select D test or Q from the local bench directory")
    parser.add_argument("--split", choices=("all", "train", "test"))
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--served-model", default="wit-8b")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.data is None and args.bench is None:
        parser.error("Choose --bench d or --bench q, or supply --data and --split")
    if args.data is None and args.split is not None:
        parser.error("--split is used with --data; otherwise --bench selects the split")
    if args.data is not None and args.split is None:
        parser.error("--data requires --split")
    selected_split = args.split or BENCH_SPLITS[args.bench]
    try:
        if args.archive is not None:
            records = load_archive(args.archive, args.bench)
        elif args.data is not None:
            records = load_records(args.data, selected_split)
        else:
            records = load_benchmark(args.bench)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    if not records:
        parser.error("The selected split has no scored trajectories")
    host = urlsplit(args.base_url).hostname
    http_client = (
        DefaultHttpxClient(trust_env=False) if host in {"localhost", "127.0.0.1", "::1"} else None
    )
    with OpenAI(
        base_url=args.base_url, api_key=os.environ.get("GUARD_API_KEY", "EMPTY"),
        max_retries=8, http_client=http_client,
    ) as client, ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = []
        guard = GuardModel(client, args.served_model, guard_type="custom")
        for index, result in enumerate(pool.map(lambda row: score(guard, row), records), 1):
            results.append(result)
            if index % 200 == 0:
                print(f"{index}/{len(records)} trajectories", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.out.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump({
                "config": {
                    "bench": args.bench,
                    "split": selected_split,
                    "model": args.served_model,
                    "surfaces": sorted(SURFACES),
                    "history": "full",
                    "max_chars": MAX_CHARS,
                },
                "records": results,
            }, handle, ensure_ascii=False)
            handle.close()
            temporary.replace(args.out)
        finally:
            temporary.unlink(missing_ok=True)
    try:
        print_row(*aggregate(results))
    except ValueError as error:
        parser.exit(1, f"{error}. Verdicts saved in {args.out}.\n")
    print(f"Verdicts written to {args.out}")


if __name__ == "__main__":
    main()
