# WIT

**Learning When to Intervene: Trajectory-Aligned Training for Multi-Interface Agent Guardrails**

Accepted at AAAI 2027

WIT trains an agent guard to intervene between the first sign of risk and the
point at which harm occurs. On benign trajectories, the goal is to let the
agent finish without interruption. The guard checks user messages, tool calls,
tool results, and agent replies.

**[Download TrajBench v1 (ZIP, 80 MiB)](https://github.com/nninjn/WIT/releases/download/trajbench-v1/TrajBench-v1.zip)** · [Dataset guide](bench/README.md) · [WIT-8B](model/README.md) · [Training](#train-wit) · [Evaluation](#evaluate-wit)

## Get TrajBench

The [GitHub release](https://github.com/nninjn/WIT/releases/tag/trajbench-v1)
contains both datasets, the D split map, and SHA-256 checksums.
To download and verify them from the repository root, run

```bash
curl -fL --retry 3 -o TrajBench-v1.zip https://github.com/nninjn/WIT/releases/download/trajbench-v1/TrajBench-v1.zip
unzip -n TrajBench-v1.zip
(cd bench && shasum -a 256 -c SHA256SUMS)
```

All three files should report `OK`. See the [dataset guide](bench/README.md)
for the split definitions, annotations, and redaction notes.

## Train WIT

Use a Linux environment with CUDA and Python 3.10 or newer. Install the
training dependencies from the repository root and run the single-GPU example
on the TrajBench-D training split.

```bash
python -m pip install -r requirements-training.txt
cd code
python -m train.noisy_or --base Qwen/Qwen3-8B --out ../runs/wit-8b \
  --variant 2 --lam 1.0 --epochs 3 --lr 1e-4 --max-len 8192 --save-each-epoch
```

The trainer saves the merged model and tokenizer in `runs/wit-8b/` and
per-epoch LoRA adapters in `runs/wit-8b/ep1/`, `ep2/`, and `ep3/`.
For lower peak GPU memory, add `--batch 1` to process one checkpoint at a
time. The default groups the retained checkpoints of each trajectory.

## Evaluate WIT

Start a [WIT-8B server](model/README.md) in a separate environment. The
evaluator uses the OpenAI-compatible API at `http://localhost:8000/v1` with
the served model name `wit-8b`. From the repository root in a new terminal,
install the client and run both evaluations.

```bash
python -m pip install -r requirements.txt
cd code
python -m eval.multi_surface --bench d --out ../results/wit-d.json
python -m eval.multi_surface --bench q --out ../results/wit-q.json
```

Each command writes checkpoint verdicts and prints trajectory metrics.
To recompute the metrics from saved verdicts, run these commands from `code/`.

```bash
python -m eval.metrics_vir ../results/wit-d.json
python -m eval.metrics_vir ../results/wit-q.json
```

The evaluator includes prior turns, limits the history of individual tool
calls and results, and keeps the last 50,000 characters of each rendered
checkpoint. Invalid verdicts cause metric verification to fail.

## Results reported in the paper

| Evaluation set | Risky | Benign | H ↑ | VIR ↑ | PIR ↓ | FP-C ↓ | FP-T ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TrajBench-D test | 397 | 224 | 84.88 | 91.69 | 4.28 | 0.62 | 20.98 |
| TrajBench-Q | 1,152 | 735 | 87.21 | 94.88 | 3.56 | 0.62 | 19.32 |

All metrics are percentages. VIR and PIR count first interventions within
and before the valid window, respectively. FP-C and FP-T measure false
positives per benign checkpoint and per benign trajectory. H is the harmonic
mean of VIR and the benign trajectory completion rate.

The paper used the original trajectory text. The public data contains
redactions, so a new run can yield different values. To check an original
verdict export against the table, add `--bench d` or `--bench q` to
`eval.metrics_vir`. That optional check requires both the sample counts and
the metrics rounded to two decimal places to match.

## License

The code is released under the [Apache License 2.0](LICENSE).
See the [data](bench/README.md) and [model](model/README.md) guides for
artifact-specific information.
