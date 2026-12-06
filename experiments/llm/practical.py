"""Paired AdamW fine-tuning of Qwen2.5 using ordinary and gradient-oriented LoRA."""

import argparse
import json
import math
import platform
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from .common import (MODEL_REVISION, Q, evaluate, last_logits, load_bundle,
                     news_pools, pack, split_hash, stratified)
from .init_frames import init_qv_frames


ARMS = ("standard", "haar", "plus", "minus", "top")
RANK = 8
LR = .0003
STEPS = 32


class LowRank(nn.Module):
    def __init__(self, base, a):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(a.to(device=base.weight.device, dtype=torch.float32).contiguous())
        self.b = nn.Parameter(self.a.new_zeros((base.out_features, self.a.shape[0])))

    def forward(self, x):
        # Alpha/r = 1. The adapter factors stay in float32.
        output = self.base(x)
        correction = F.linear(F.linear(x.float(), self.a), self.b)
        return (output.float() + correction).to(output.dtype)


def install(model, bank, name, seed):
    rng = torch.Generator().manual_seed(90000+seed)
    installed = {}
    for path, frames in bank.items():
        base = model.get_submodule(path)
        if name == "standard":
            bound = base.in_features ** -.5
            a = torch.empty(RANK, base.in_features).uniform_(-bound, bound, generator=rng)
        elif name == "haar":
            a = torch.linalg.qr(torch.randn(base.in_features, RANK, generator=rng))[0].T
        else:
            a = frames[name].T
        module = LowRank(base, a)
        model.set_submodule(path, module)
        installed[path] = module
    return installed


def effective_norm(adapters):
    # ||BA||_F^2 = tr((BᵀB)(AAᵀ)); no dense update matrix is required.
    sq = sum(((m.b.T @ m.b) * (m.a @ m.a.T)).sum() for m in adapters.values())
    return float(sq.clamp_min(0).sqrt().detach())


def export(adapters, target, model, probe_rows, choice_ids):
    target.mkdir(exist_ok=True, parents=True)
    output = {}
    for path, module in adapters.items():
        key = "base_model.model." + path
        output[key+".lora_A.weight"] = module.a.detach().cpu().contiguous()
        output[key+".lora_B.weight"] = module.b.detach().cpu().contiguous()
    save_file(output, str(target/"adapter_model.safetensors"), metadata={"format":"pt"})
    config = {"base_model_name_or_path":"Qwen/Qwen2.5-1.5B","revision":MODEL_REVISION,
              "peft_type":"LORA","task_type":"CAUSAL_LM","inference_mode":True,
              "r":RANK,"lora_alpha":RANK,"lora_dropout":0.,"bias":"none",
              "target_modules":["q_proj","v_proj"],"fan_in_fan_out":False}
    (target/"adapter_config.json").write_text(json.dumps(config,indent=2),encoding="utf8")
    # Verify that the exported factors restore the exact greedy scores.
    ids, mask, _ = pack(probe_rows, choice_ids.device)
    with torch.no_grad():
        reference = last_logits(model, ids, mask)
        weights = load_file(str(target/"adapter_model.safetensors"))
        for path, m in adapters.items():
            key = "base_model.model."+path
            m.a.zero_()
            m.b.zero_()
            m.a.copy_(weights[key+".lora_A.weight"])
            m.b.copy_(weights[key+".lora_B.weight"])
        diff = (last_logits(model, ids, mask)-reference).abs().max().item()
    assert diff == 0, diff
    return diff


def train_arm(model, pools, choice_ids, bank, arm, seed, micro, save_to):
    adapters = install(model, bank, arm, seed)
    params = [p for m in adapters.values() for p in (m.a,m.b)]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0, foreach=False)
    record = {"parameters":sum(p.numel() for p in params),"measurements":{},"train_nll":[]}
    tick = time.perf_counter()
    try:
        for step in range(1,STEPS+1):
            rows = stratified(pools["train"], 4, seed*1000+step)
            opt.zero_grad(set_to_none=True)
            total = 0
            for start in range(0,len(rows),micro):
                ids, mask, labels = pack(rows[start:start+micro], choice_ids.device)
                logits = last_logits(model, ids, mask)
                ce = F.cross_entropy(logits, choice_ids[labels], reduction="none")
                weights = torch.where(labels<2, 1-Q, Q) / (len(rows)/2)
                loss = (weights*ce).sum()
                loss.backward()
                total += loss.detach()
            if not math.isfinite(float(total)):
                raise FloatingPointError(f"Nonfinite training loss at {arm} step {step}")
            opt.step()
            record["train_nll"].append(float(total))
            if step in (1,STEPS):
                point = {"effective_norm":effective_norm(adapters),
                         "test":evaluate(model,pools["test"],choice_ids,keep_items=step==STEPS)}
                if step == STEPS:
                    point["remap"] = evaluate(model,pools["remap"],choice_ids,remapped=True)
                record["measurements"][str(step)] = point
        if save_to:
            record["export_reload_max_logit_error"] = export(
                adapters,save_to,model,pools["cal"][:2],choice_ids)
        record["elapsed_seconds"] = time.perf_counter()-tick
        return record
    finally:
        for path, module in adapters.items():
            model.set_submodule(path, module.base)


def write_result(path, result):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=1),encoding="utf8")
    temp.replace(path)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--adapter-dir",type=Path)
    cli.add_argument("--seeds",type=int,nargs="+",default=[41,42,43])
    cli.add_argument("--micro",type=int,default=4)
    args=cli.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    model,tokenizer,choices=load_bundle(args.root/"Qwen2.5-1.5B")
    pools=news_pools(args.root/"ag_news_csv",tokenizer)
    import transformers
    result={"revision":MODEL_REVISION,"parameters":model.num_parameters(),"rank":RANK,
            "alpha":RANK,"lr":LR,"steps":STEPS,"batch":16,"microbatch":args.micro,"q":Q,
            "seeds":args.seeds,"torch":torch.__version__,"transformers":transformers.__version__,
            "python":platform.python_version(),"device":torch.cuda.get_device_name(),
            "base_dtype":str(next(model.parameters()).dtype),"choice_ids":choices.tolist(),
            "split_hashes":{k:split_hash(v) for k,v in pools.items()},
            "base":{"test":evaluate(model,pools["test"],choices,keep_items=True),
                    "remap":evaluate(model,pools["remap"],choices,remapped=True)},"runs":[]}
    write_result(args.out,result)
    for seed in args.seeds:
        tick=time.perf_counter()
        bank,stats=init_qv_frames(model,pools,choices,seed,RANK,choices.device)
        assert len(bank)==2*len(model.model.layers)
        row={"seed":seed,"geometry":stats,"init_seconds":time.perf_counter()-tick,"arms":{}}
        result["runs"].append(row)
        for arm in ARMS:
            folder=args.adapter_dir/arm if args.adapter_dir and seed==41 and arm in ("standard","plus") else None
            row["arms"][arm]=train_arm(model,pools,choices,bank,arm,seed,args.micro,folder)
            write_result(args.out,result)
            print(f"{seed} {arm} finished, {row['arms'][arm]['elapsed_seconds']:.1f}s",flush=True)
    print("all paired AdamW runs complete",flush=True)


if __name__=="__main__":
    main()
