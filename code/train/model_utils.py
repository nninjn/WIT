"""Tokenization and LoRA settings shared by WIT training."""

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"]


def _encode_prompt(tokenizer, messages, enable_thinking=None):
    """apply_chat_template 在不同 transformers 版本返回 list / BatchEncoding,统一成 list[int]。
    enable_thinking 给 Qwen3 类模型关思考(不支持则忽略)。"""
    kw = {} if enable_thinking is None else {"enable_thinking": enable_thinking}
    try:
        out = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, **kw)
    except TypeError:
        out = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
    if hasattr(out, "input_ids"):
        out = out["input_ids"]
    if len(out) > 0 and isinstance(out[0], (list, tuple)):
        out = out[0]
    return list(out)
