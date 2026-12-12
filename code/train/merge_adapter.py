"""合并 base + LoRA adapter → 完整模型目录(供 vLLM serve)。用于 epoch 扫描逐个评测。
  python -m train.merge_adapter --base <base> --adapter <ep_dir> --out <tmp_dir>
"""
import argparse
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

import peft.import_utils as _piu
_piu.is_torchao_available = lambda: False
try:
    import peft.tuners.lora.torchao as _plt
    _plt.is_torchao_available = lambda: False
except Exception:
    pass

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    m = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, device_map={"": a.device})
    m = PeftModel.from_pretrained(m, a.adapter)
    m = m.merge_and_unload()
    os.makedirs(a.out, exist_ok=True)
    m.save_pretrained(a.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(a.base).save_pretrained(a.out)
    print("merged ->", a.out)
