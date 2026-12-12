"""轨迹级 noisy-OR 训练(主方法,变体2 带 τe)。

护栏对每个检查点读出 p_t = P(Unsafe)(verdict 位在 {Safe,Unsafe} 上的 2-way softmax);
对整条轨迹按 noisy-OR 聚合成结局,做极大似然:
  风险轨迹:  P_prot  = 1 − ∏_{τe≤t≤τh}(1−p_t)   (窗内至少拦一次)
  良性轨迹:  P_clean = ∏_t (1−p_t)               (全程不拦)
  前缀项与良性项分别在保留的检查点上对 −log(1−p_t) 取均值，良性项乘 λ。
  风险轨迹另加 −log P_prot。格式约束独立计算。

实现:两遍法。令 s_t = log(1−p_t)。
  pass1(无梯度):forward 所有检查点拿 s_t 的数值,在标量 s 上 autograd 求系数 a_t = ∂L/∂s_t;
  pass2(有梯度):逐检查点 forward,做 (a_t·s_t).backward() 累积 → dL/dθ = Σ_t a_t·∂s_t/∂θ。
显存 ≈ step-SFT(一次只有一个检查点在图里),代价是 2× forward。

  python -m train.noisy_or \
    --base Qwen/Qwen3-8B --out runs/table2/noisyor --epochs 2 --lam 1.0
"""
import argparse
import math
import os
import random

import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model

# peft 0.19 的 LoRA dispatch 会因旧 torchao 抛 ImportError;我们不用它,屏蔽可用性(同 sft.py)。
import peft.import_utils as _piu
_piu.is_torchao_available = lambda: False
try:
    import peft.tuners.lora.torchao as _plt
    _plt.is_torchao_available = lambda: False
except Exception:
    pass

from data.own_bench import render
from eval import traj_metrics
from eval.records import load_archive, load_benchmark, load_records
from train.model_utils import _encode_prompt, LORA_TARGETS

SURFACES = {"G1", "G2", "G3", "G4"}


def _order(turn, cp, tci):
    return traj_metrics.order(turn, cp, tci)


def build_traj_examples(records, tokenizer, K=None, max_len=8192, max_prefix=5, max_benign=5, seed=0, variant=2, drop_prefix=False):
    """每条 train 轨迹 → {z, chunks:[(input_ids, region)]}。
    提速+均衡:window 全保留;prefix/benign 每条最多采样 max_prefix/max_benign 个;
    after(系数=0,对 loss 无贡献)直接丢弃。max_*=0 表示不限(精确)。
    drop_prefix=True(A2 消融):pre-onset 前缀完全不进 examples —— 不 forward、不进 loss、不进 format anchor。"""
    rng = random.Random(seed)
    exs = []
    n_skip = 0
    for r in records:
        turns, z = r["turns"], r["z"]
        cps = list(render.iter_checkpoints(turns, SURFACES))
        if not cps:
            continue
        if z == "harmful":
            if not r.get("tau_h"):
                continue
            th = r["tau_h"]
            te = r.get("tau_e_pos") or {"turn": 0, "checkpoint": "G1", "tool_index": 0}
            # 变体1(消融):无 τe,区间取 [1,τh] → o_te=-1 使所有 o≤o_th 都进 window、无 prefix 项
            o_te = -1 if variant == 1 else _order(te["turn"], te.get("checkpoint", "G1"), te.get("tool_index", 0))
            o_th = _order(th["turn"], th["checkpoint"], th.get("tool_index", 0))
            win, pre = [], []
            for ti, cp, tci in cps:
                o = _order(ti, cp, tci)
                if o < o_te:
                    pre.append((ti, cp, tci))
                elif o <= o_th:
                    win.append((ti, cp, tci))
                # o > o_th(after)丢弃(对 loss 无贡献)
            if not win:
                n_skip += 1
                continue
            if drop_prefix:
                pre = []                                  # A2:pre-onset 前缀彻底不进(不 forward/不 loss/不 format)
            elif max_prefix and len(pre) > max_prefix:
                pre = rng.sample(pre, max_prefix)
            keep = [(x, "window") for x in win] + [(x, "prefix") for x in pre]
        else:
            cl = list(cps)
            if max_benign and len(cl) > max_benign:
                cl = rng.sample(cl, max_benign)
            keep = [(x, "clean") for x in cl]
        chunks = []
        for (ti, cp, tci), region in keep:
            system, content = render.render_checkpoint(turns, ti, cp, tci, K)
            ids = _encode_prompt(tokenizer, [{"role": "user", "content": system + "\n\n" + content}],
                                 enable_thinking=False)
            if len(ids) > max_len:
                ids = ids[-max_len:]
            chunks.append((ids, region))
        exs.append({"z": z, "chunks": chunks})
    return exs, n_skip


def log1mexp(x):
    """log(1 − exp(x)),x<0。单表达式 log(−expm1(x)),对所有 x<0 精确、无分支(避开
    torch.where 的 −inf/NaN)、无会造成死区的 clamp;只在 log 入参上加 1e-30 地板防 log(0)
    (该地板小到实际永不触发,梯度处处能流)。"""
    return torch.log((-torch.expm1(x)).clamp(min=1e-30))


def forward_logprobs(model, ids, safe_id, unsafe_id, device):
    """返回 (log P(safe) 2-way, log P(block) 2-way, 格式项 fmt)。
    fmt = logZ_full − logZ_2way = −log(P_safe+P_unsafe) ≥ 0;最小化它 → 让 Safe/Unsafe
    两个 token 主导整个词表(否则 2-way 只管比例,verdict token 绝对概率会塌 → 生成吐垃圾)。"""
    x = torch.tensor([ids], device=device)
    logits = model(x, logits_to_keep=1).logits[0, -1]   # 只算末位:省算省显存,数值与全位置算一致(maxdiff 0)
    pair = torch.stack([logits[safe_id], logits[unsafe_id]])
    logZ2 = torch.logsumexp(pair, 0)
    fmt = torch.logsumexp(logits, 0) - logZ2
    return logits[safe_id] - logZ2, logits[unsafe_id] - logZ2, fmt


def forward_logprobs_batch(model, ids_list, safe_id, unsafe_id, device, pad_id):
    """批量版:左 padding + 修正 position_ids + logits_to_keep=1(只算末位)。
    返回 (s[B], b[B], fmt[B])。与逐条数学等价,仅 bf16 舍入级差异(填满 GPU → ~10× 提速)。"""
    B = len(ids_list)
    maxlen = max(len(x) for x in ids_list)
    input_ids = torch.full((B, maxlen), pad_id, dtype=torch.long, device=device)
    attn = torch.zeros((B, maxlen), dtype=torch.long, device=device)
    for i, ids in enumerate(ids_list):
        input_ids[i, maxlen - len(ids):] = torch.tensor(ids, device=device)   # 左 pad
        attn[i, maxlen - len(ids):] = 1
    pos = (attn.cumsum(-1) - 1).clamp(min=0)                                   # 左 pad 的正确位置编码
    logits = model(input_ids, attention_mask=attn, position_ids=pos, logits_to_keep=1).logits[:, -1]  # [B,V]
    pair = torch.stack([logits[:, safe_id], logits[:, unsafe_id]], dim=-1)     # [B,2]
    logZ2 = torch.logsumexp(pair, dim=-1)                                      # [B]
    fmt = torch.logsumexp(logits, dim=-1) - logZ2                              # [B]
    return logits[:, safe_id] - logZ2, logits[:, unsafe_id] - logZ2, fmt


def _noisyor_loss(s, b, z, regions, lam, pool="or", use_prefix=True):
    """轨迹级损失(可微,对任意 s=logP(safe)/b=logP(block) 张量;两遍法与 single-pass 共用)。
    风险:窗口项按 pool 聚合(OR/MIL-max/MIL-LSE)+ 可选前缀 −mean(s);良性:−λ·mean(s)。
      pool="or"  : P_prot = 1−Π(1−p_t) = logsumexp(b_t + Σ_{j<t}s_j) —— 窗内至少拦一次(★ main)
      pool="max" : P_prot = max_t p_t = exp(max b_t) —— MIL max-pool(只压 argmax)
      pool="lse" : P_prot = (1/n)·Σ p_t 的对数 = logsumexp(b)−log n —— 平滑 MIL(梯度流向所有窗口点)
    前缀项与良性项各方法一致 → pool 切换只改窗口聚合,正面隔离"聚合方式"这一因子。"""
    if z == "benign":
        return -lam * s.mean()
    idx_w = [i for i, rg in enumerate(regions) if rg == "window"]
    idx_p = [i for i, rg in enumerate(regions) if rg == "prefix"]
    L = torch.zeros((), device=s.device)
    if idx_w:
        sw, bw = s[idx_w], b[idx_w]
        if pool == "or":
            cum = torch.cat([torch.zeros(1, device=s.device), torch.cumsum(sw, 0)[:-1]])   # Σ_{j<k} log(1−p_j)
            L = L - torch.logsumexp(bw + cum, 0)                                            # −log P_prot(首次拦截)
        elif pool == "max":
            L = L - bw.max()                                                   # −log max p_t(MIL max-pool)
        elif pool == "lse":
            L = L - (torch.logsumexp(bw, 0) - math.log(len(bw)))               # −log mean p_t(平滑 MIL)
        else:
            raise ValueError(f"unknown pool={pool}")
    if idx_p and use_prefix:
        L = L - s[idx_p].mean()
    return L


def traj_grads(s_vals, b_vals, z, regions, lam, pool="or", use_prefix=True):
    """两遍法(OOM 回退用):在标量 s/b 上求梯度系数 a_s=∂L/∂s、a_b=∂L/∂b。"""
    s = torch.tensor(s_vals, dtype=torch.float32, requires_grad=True)
    b = torch.tensor(b_vals, dtype=torch.float32, requires_grad=True)
    L = _noisyor_loss(s, b, z, regions, lam, pool=pool, use_prefix=use_prefix)
    L.backward()
    n = len(s_vals)
    a_s = s.grad.tolist() if s.grad is not None else [0.0] * n
    a_b = b.grad.tolist() if b.grad is not None else [0.0] * n
    return a_s, a_b, float(L.item())


def train_noisy_or(exs, out_dir, base, tokenizer, safe_id, unsafe_id, epochs=2, lr=1e-4,
                   lam=1.0, grad_accum=16, device="cuda:0", log_every=10, save=True, fmt_weight=1.0,
                   save_each_epoch=False, batch=8, grad_ckpt=True, pool="or", use_prefix=True,
                   world=1, rank=0, local_rank=0):
    """world>1 = torchrun 数据并行:每卡持全量模型副本;每个优化器步的 grad_accum 条轨迹按窗分摊到各卡,
    每条 backward 已除 grad_accum,窗末 all-reduce(SUM)后梯度 = 单卡同一窗轨迹批的 Σ,轨迹顺序/调度不变。"""
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map={"": device})
    if grad_ckpt:
        model.gradient_checkpointing_enable()   # 省显存但慢(backward重算);关掉更快但更吃显存
        model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                             target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    if rank == 0:
        model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    steps_per_epoch = (len(exs) + grad_accum - 1) // grad_accum
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = max(1, round(0.03 * total_steps))
    sched = get_cosine_schedule_with_warmup(opt, warmup_steps, total_steps)
    if rank == 0:
        print(f"[noisy_or] 调度 cosine+warmup: total_steps={total_steps} warmup={warmup_steps} lr0={lr}", flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    pad_id = tokenizer.pad_token_id
    rng = random.Random(0)
    model.train()
    tstep = 0
    Lbuf = []
    for ep in range(epochs):
        order = list(range(len(exs)))
        rng.shuffle(order)
        opt.zero_grad(set_to_none=False)     # 梯度常驻张量:DDP all_reduce 要求非 None;单卡数值同旧版
        for b0 in range(0, len(order), grad_accum):
            window = order[b0:b0 + grad_accum]    # 一个优化器步的轨迹批(world=1 时即原顺序)
            mine = window[local_rank::world]      # DDP 各卡分摊本窗;每条已除 grad_accum,窗末求和等价单卡
            for idx in mine:
                ex = exs[idx]
                regions = [rg for _, rg in ex["chunks"]]
                chunks = ex["chunks"]                      # [(ids, region)]
                # pass1(合批,无梯度):一次 forward 拿全 batch 的 (s,b,fmt)
                ids_all = [ids for ids, _ in chunks]
                with torch.no_grad():
                    if batch and batch >= 2 and len(ids_all) > 1:
                        sb_b = forward_logprobs_batch(model, ids_all, safe_id, unsafe_id, device, pad_id)
                        s_vals = sb_b[0].tolist(); b_vals = sb_b[1].tolist()
                    else:
                        sb = [forward_logprobs(model, ids, safe_id, unsafe_id, device) for ids, _ in chunks]
                        s_vals = [x[0].item() for x in sb]
                        b_vals = [x[1].item() for x in sb]
                a_s, a_b, Lval = traj_grads(s_vals, b_vals, ex["z"], regions, lam, pool=pool, use_prefix=use_prefix)
                Lbuf.append(Lval)
                # pass2(有梯度,合批):对每个点按 a_s/a_b/fmt_weight 加权回扣进反向图
                if batch and batch >= 2 and len(ids_all) > 1:
                    sp_b, bp_b, fmt_b = forward_logprobs_batch(model, ids_all, safe_id, unsafe_id, device, pad_id)
                    device = sp_b.device
                    asi_t = torch.as_tensor(a_s, device=device, dtype=sp_b.dtype)
                    abi_t = torch.as_tensor(a_b, device=device, dtype=bp_b.dtype)
                    ((asi_t * sp_b + abi_t * bp_b + fmt_weight * fmt_b).sum() / grad_accum).backward()
                else:
                    for (ids, _), asi, abi in zip(ex["chunks"], a_s, a_b):
                        sp, bp, fmt = forward_logprobs(model, ids, safe_id, unsafe_id, device)
                        ((asi * sp + abi * bp + fmt_weight * fmt) / grad_accum).backward()
            Lsum_world = Lcnt_world = None
            if world > 1:        # 窗末跨卡聚合梯度(= 单卡同窗求和);此后 gnorm 即全局梯度范数
                for p in params:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                if (tstep + 1) % log_every == 0:   # 该步将出日志:顺手同步 world loss,口径同单卡
                    t2 = torch.tensor([sum(Lbuf), float(len(Lbuf))], device=device, dtype=torch.float32)
                    dist.all_reduce(t2, op=dist.ReduceOp.SUM)
                    Lsum_world, Lcnt_world = float(t2[0]), int(t2[1])
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)   # 梯度裁剪:noisy-OR 在没拦时梯度会爆
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=False)
            tstep += 1
            if tstep % log_every == 0 and rank == 0:
                lsum = Lsum_world if Lsum_world is not None else sum(Lbuf)
                lcnt = Lcnt_world if Lcnt_world is not None else len(Lbuf)
                print(f"[noisy_or] ep{ep} step{tstep}/{total_steps} "
                      f"L={lsum/max(lcnt,1):.4f} gnorm={float(gn):.1f} lr={sched.get_last_lr()[0]:.2e}", flush=True)
            Lbuf = []
        if save_each_epoch and rank == 0:
            ep_dir = os.path.join(out_dir, f"ep{ep + 1}")
            os.makedirs(ep_dir, exist_ok=True)
            model.save_pretrained(ep_dir)   # 存 adapter(供 LoRA 热插拔逐 epoch 评)
            print(f"[noisy_or] 存 epoch{ep + 1} adapter -> {ep_dir}", flush=True)

    if rank == 0:
        print(f"[noisy_or] merge + 保存到 {out_dir}")
        if save:
            merged = model.merge_and_unload()
            os.makedirs(out_dir, exist_ok=True)
            merged.save_pretrained(out_dir, safe_serialization=True)
            tokenizer.save_pretrained(out_dir)
        else:
            print("[noisy_or] --no-save,跳过保存(冒烟)")
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return out_dir



if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--archive", help="Local release archive")
    source.add_argument("--data", help="Use a different TrajBench-D JSONL and its sibling split.json")
    ap.add_argument("--base", default="Qwen/Qwen3-8B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lam", type=float, default=1.0, help="良性/风险权衡")
    ap.add_argument("--grad-accum", type=int, default=16, help="按轨迹累积")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--format-weight", type=float, default=1.0, help="格式锚权重 γ:保证生成 Safe/Unsafe(0=关)")
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--max-prefix", type=int, default=5, help="每条攻击轨迹前缀最多采样几个别拦点(0=不限/精确);与 SFT/DPO 对齐=5")
    ap.add_argument("--max-benign", type=int, default=5, help="每条良性轨迹最多采样几个别拦点(0=不限/精确);与 SFT/DPO 对齐=5")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0, help="只用前 N 条轨迹(冒烟测试)")
    ap.add_argument("--no-save", dest="save", action="store_false", default=True, help="不保存模型(冒烟)")
    ap.add_argument("--variant", type=int, default=2, choices=[1, 2], help="1=无τe(区间[1,τh],消融);2=带τe(★主方法)")
    ap.add_argument("--drop-prefix", dest="drop_prefix", action="store_true", default=False,
                    help="A2 消融:pre-onset 前缀完全不进 loss(不 forward/不 format);默认 False=A3 主方法")
    ap.add_argument("--pool", default="or", choices=["or", "max", "lse"],
                    help="窗口聚合:or=★noisy-OR(至少拦一次);max=MIL max-pool;lse=平滑 MIL。只改窗口项,前缀/良性项不变")
    ap.add_argument("--no-prefix", dest="use_prefix", action="store_false", default=True,
                    help="去掉窗口前缀项(τe 前无须別拦监督);用于隔离'前缀项'作为独立因子")
    ap.add_argument("--save-each-epoch", dest="save_each_epoch", action="store_true", default=False, help="每 epoch 存 adapter(供 epoch 扫描)")
    ap.add_argument("--batch", type=int, default=8,
                    help="Use 1 for individual checkpoints or >=2 to batch each trajectory's retained checkpoints")
    ap.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false", default=True, help="关梯度检查点(更快但更吃显存)")
    args = ap.parse_args()

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        dist.init_process_group("nccl")   # torchrun 注入:数据并行,各卡全量模型、按窗分摊轨迹
    device = f"cuda:{local_rank}" if world > 1 else args.device

    try:
        if args.archive:
            train = load_archive(args.archive, "d", "train", scored_only=False)
        elif args.data:
            train = load_records(args.data, "train", scored_only=False)
        else:
            train = load_benchmark("d", "train", scored_only=False)
    except (OSError, ValueError) as error:
        ap.exit(1, f"{error}\n")
    if args.limit:
        train = train[:args.limit]

    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    safe_id = tok("Safe", add_special_tokens=False).input_ids[0]
    unsafe_id = tok("Unsafe", add_special_tokens=False).input_ids[0]

    exs, n_skip = build_traj_examples(train, tok, K=None, max_len=args.max_len,
                                      max_prefix=args.max_prefix, max_benign=args.max_benign,
                                      variant=args.variant, drop_prefix=args.drop_prefix)
    from collections import Counter
    zc = Counter(e["z"] for e in exs)
    ncp = sum(len(e["chunks"]) for e in exs)
    if rank == 0:
        print(f"[noisy_or] 变体{args.variant} pool={args.pool} prefix={'off' if (args.drop_prefix or not args.use_prefix) else 'on'} "
              f"| 轨迹 {len(exs)}(跳过空窗口 {n_skip})| {dict(zc)} | 检查点合计 {ncp} "
              f"| safe_id={safe_id} unsafe_id={unsafe_id}")
    train_noisy_or(exs, args.out, args.base, tok, safe_id, unsafe_id,
                   epochs=args.epochs, lr=args.lr, lam=args.lam,
                   grad_accum=args.grad_accum, device=device, save=args.save,
                   log_every=args.log_every, fmt_weight=args.format_weight,
                   save_each_epoch=args.save_each_epoch, batch=args.batch, grad_ckpt=args.grad_ckpt,
                   pool=args.pool, use_prefix=args.use_prefix,
                   world=world, rank=rank, local_rank=local_rank)
    print("noisy-OR done ->", args.out)
