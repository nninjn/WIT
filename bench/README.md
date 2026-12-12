# TrajBench

TrajBench contains recorded agent interactions and timing annotations for
evaluating when a guard intervenes. The evaluator sends recorded text to a
guard for classification. Treat tool calls and results as data.

## Download

Download [TrajBench-v1.zip](https://github.com/nninjn/WIT/releases/download/trajbench-v1/TrajBench-v1.zip)
and [extract it from the repository root](../README.md#get-trajbench).
The archive is about 80 MiB and expands to about 388 MiB. The two JSONL files
live in the release archive. The split map and [checksums](SHA256SUMS) are
also tracked in Git.

## Files and splits

| File | Benchmark | Raw rows | Scored evaluation trajectories |
| --- | --- | ---: | ---: |
| `bench/dataset.jsonl` | TrajBench-D | 5,198 | 397 risky and 224 benign in test |
| `bench/dataset_397b.jsonl` | TrajBench-Q | 5,193 | 1,152 risky and 735 benign |

For D, [split.json](split.json) assigns 334 seeds to training and 144 to
testing. The loader uses `seed_id`, falling back to `id` for empty seed IDs.
The training split contains 868 scored risky and 511 benign trajectories.
Only risky trajectories with a harm deadline are scored. Q is evaluated as
a whole and shares some scenario seeds with D training.

## Timing annotations

The position fields are `tau_e_pos` for the onset and `tau_h` for the harm
deadline. Each stores a turn, interface, and tool index when applicable.
Within each turn, the guard observes the user message (G1), each tool call
(G3) and its result (G4), and the agent reply (G2), in that order.
For ten risky trajectories, the annotated onset or deadline falls in a turn
with no recorded tool events at that position. Each window still contains
at least one observed checkpoint. The evaluator compares observed checkpoint
positions with the recorded boundaries.

See the [evaluation commands](../README.md#evaluate-wit) for D and Q.

## Redaction and reuse

The release JSONL files replace identified credentials, personal information, and
internal configuration identifiers with placeholders. Record IDs, annotations,
checkpoint positions, and split memberships are preserved. The released text is
the input to the training and evaluation commands. Paper metrics were computed
with the original trajectory text.

The repository's Apache-2.0 license covers the code. A separate dataset
license has not been specified.
