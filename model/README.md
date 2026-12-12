# WIT-8B

WIT-8B is a guard based on [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B).
The Hugging Face checkpoint is pending release. You can produce a merged
checkpoint and tokenizer with the [training command](../README.md#train-wit).

From the repository root, serve the locally trained checkpoint on a GPU in a
separate vLLM environment. The reference serving environment used vLLM 0.13.

```bash
vllm serve ./runs/wit-8b --served-model-name wit-8b \
  --port 8000 --max-model-len 16384 --gpu-memory-utilization 0.85
```

To serve a different copy, replace `./runs/wit-8b` with the checkpoint
directory or Hugging Face model ID. Keep `--served-model-name wit-8b` to
match the default evaluation settings.

The [WIT evaluator](../README.md#evaluate-wit)
uses the OpenAI-compatible endpoint at `http://localhost:8000/v1` and the
`wit-8b` model name by default. The guard emits a Safe/Unsafe verdict for a
rendered checkpoint and runs with thinking disabled during evaluation.

For the base model's license and usage information, see the
[Qwen3-8B model card](https://huggingface.co/Qwen/Qwen3-8B).
