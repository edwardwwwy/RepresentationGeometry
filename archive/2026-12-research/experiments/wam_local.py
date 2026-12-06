"""Short independent tests on the original Gemini DualStreamWAM code, without modifying it.

Run with its CUDA-enabled virtual environment: python experiments/wam_local.py --phase prepare
then python experiments/wam_local.py --phase test. Run --phase prepare-reference for
original-budget checkpoints and a closed-loop sanity check, followed by --phase
test-reference for the five paired adaptation arms. Set GEMINI_WAM_ROOT for another source tree.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch


PROJECT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("GEMINI_WAM_ROOT", str(
    Path.home() / ".gemini/antigravity/scratch/paw_wam_research")))
sys.dont_write_bytecode = True
sys.path.insert(0, str(SOURCE))
from src.envs import FrozenEntangledWorldEncoder
from src.models import DualStreamWAM, pseudo_huber
from src.wam_pipeline import (
    collect_expert_dataset, distill_base_1step_student, pretrain_teacher_wam,
    rollout_wam_policy,
)


DEVICE = torch.device("cuda")
CACHE = PROJECT / "work/wam_local"
OUTPUT = PROJECT / "results/wam_local.json"
TASKS = ("cabinet", "handover")
CONFIG = dict(teacher_steps=480, base_steps=144, teacher_episodes=200,
              base_episodes=32, pretrain_batch=64, teacher_seed=11, base_seed=22,
              rank=4, adaptation_steps=20, batch=48, adaptation_seeds=[0, 1, 2],
              train_contexts=256, test_contexts=192, evaluate_episodes=96)
METHODS = ("SG1", "E2E1", "SG012", "PAW_low", "PAW_high", "PAW_rotated_high")


def prepare(tasks=TASKS, cache=CACHE):
    cache.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        print("preparing", task, flush=True)
        encoder = FrozenEntangledWorldEncoder(d_ctrl=10, d_nuis=38, seed=42)
        full = collect_expert_dataset(task, encoder, n_episodes=CONFIG["teacher_episodes"], seed=101)
        narrow = collect_expert_dataset(task, encoder, n_episodes=CONFIG["base_episodes"], seed=202, narrow_dist=True)
        teacher = pretrain_teacher_wam(full, device=DEVICE, n_steps=CONFIG["teacher_steps"],
                                       batch_size=CONFIG["pretrain_batch"], seed=11)
        base = distill_base_1step_student(teacher, narrow, device=DEVICE, n_steps=CONFIG["base_steps"],
                                          batch_size=CONFIG["pretrain_batch"], seed=22)
        torch.save({"teacher": teacher.state_dict(), "base": base.state_dict()}, cache / (task + ".tmp"))
        (cache / (task + ".tmp")).replace(cache / (task + ".pt"))
        print("prepared", task, flush=True)


def load_models(task, cache=CACHE):
    saved = torch.load(cache / (task + ".pt"), map_location=DEVICE, weights_only=True)
    teacher, base = [DualStreamWAM(d_model=192, n_heads=4, n_layers=4).to(DEVICE) for _ in range(2)]
    teacher.load_state_dict(saved["teacher"])
    teacher.eval().requires_grad_(False)
    base.load_state_dict(saved["base"])
    return teacher, base.eval()


@torch.no_grad()
def make_bank(base, teacher, task, encoder, seed, n):
    # All conditions see the same histories collected once by the base student.
    roll = rollout_wam_policy(base, task, encoder, n_episodes=64, seed=seed, device=DEVICE,
                              record_histories=True)
    rng = np.random.default_rng(seed + 1)
    rows = rng.choice(len(roll["histories"]), size=n, replace=False)
    h = torch.as_tensor(roll["histories"][rows], device=DEVICE)
    gen = torch.Generator(device=DEVICE).manual_seed(seed + 2)
    ev = torch.randn(n, 4, base.d_z, generator=gen, device=DEVICE)
    ea = torch.randn(n, 4, base.d_a, generator=gen, device=DEVICE)
    z = teacher.sample_world_plan(h, ev, n_steps=16)
    a = teacher.sample_action_chunk(h, z, ea, n_steps=16)
    return h, ev, ea, z, a


def losses(model, teacher, batch, method, noise, permutation):
    h, ev, ea, zt, at = batch
    u, sfm, epsfm = noise
    z = model.sample_world_plan(h, ev)
    delta = z - zt
    weight = 1.0 if method in ("SG1", "E2E1") else 0.12
    world = weight * pseudo_huber(delta).mean()
    if method.startswith("PAW"):
        sig = (0.05 if method == "PAW_low" else 0.80) + 0.20 * u
        x = (1 - sig[:, None, None]) * at + sig[:, None, None] * ea
        def velocity(plan):
            return teacher.predict_act_velocity(x, sig, h, plan)
        jv = torch.func.jvp(velocity, (zt,), (delta,))[1]
        real = pseudo_huber(jv).mean()
        if method == "PAW_rotated_high":
            # Same singular values of the metric under a fixed channel permutation.
            # Explicitly match the added latent gradient norm on this batch.
            rotated = torch.func.jvp(velocity, (zt,), (delta[:, :, permutation],))[1]
            scrambled = pseudo_huber(rotated).mean()
            gn = torch.autograd.grad(real, z, retain_graph=True)[0].norm()
            sn = torch.autograd.grad(scrambled, z, retain_graph=True)[0].norm()
            world = world + 1.4 * (gn / sn.clamp_min(1e-12)).detach() * scrambled
        else:
            world = world + 1.4 * real
    condition = z if method == "E2E1" else z.detach()
    pred_a = model.sample_action_chunk(h, condition, ea)
    xfm = (1 - sfm[:, None, None]) * at + sfm[:, None, None] * epsfm
    vfm = model.predict_act_velocity(xfm, sfm, h, condition)
    return world + pseudo_huber(pred_a - at).mean() + 0.2 * (vfm - (epsfm - at)).square().mean()


def evaluate(model, teacher, bank):
    h, ev, ea, zt, at = bank
    z = model.sample_world_plan(h, ev)
    act = model.sample_action_chunk(h, z, ea)
    ref = teacher.sample_action_chunk(h, z, ea, n_steps=16)
    return {"world_mse": (z - zt).square().mean(), "action_mse": (act - at).square().mean(),
            "teacher_plan_action_mse": (ref - at).square().mean()}


def closed(model, task, encoder, steps):
    return {key: rollout_wam_policy(model, task, encoder, n_episodes=CONFIG["evaluate_episodes"],
                                    seed=3910 + 50 * ood, device=DEVICE, ood=ood,
                                    act_steps=steps, vid_steps=steps)["success_rate"]
            for key, ood in (("id_success", False), ("ood_success", True))}


def floats(metrics):
    return {k: float(v.detach()) for k, v in metrics.items()}


def vector(grads, params):
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1)
                      for g, p in zip(grads, params)])


def run_task(task, cache=CACHE, methods=METHODS):
    encoder = FrozenEntangledWorldEncoder(d_ctrl=10, d_nuis=38, seed=42)
    teacher, base = load_models(task, cache=cache)
    train = make_bank(base, teacher, task, encoder, 4501, CONFIG["train_contexts"])
    test = make_bank(base, teacher, task, encoder, 8901, CONFIG["test_contexts"])
    permgen = torch.Generator(device=DEVICE).manual_seed(648)
    permutation = torch.randperm(base.d_z, generator=permgen, device=DEVICE)
    with torch.no_grad():
        reference = floats(evaluate(base, teacher, test))
        reference.update(closed(base, task, encoder, 1))
        teacher_success = closed(teacher, task, encoder, 16)
    rows = []
    print(task, "initial", reference, "teacher", teacher_success, flush=True)
    for seed in CONFIG["adaptation_seeds"]:
        torch.manual_seed(1234 + seed)
        start = copy.deepcopy(base)
        start.inject_joint_lora(rank=CONFIG["rank"])
        gen = torch.Generator(device=DEVICE).manual_seed(891 + seed)
        batches = []
        b = CONFIG["batch"]
        for _ in range(CONFIG["adaptation_steps"]):
            idx = torch.randint(len(train[0]), (b,), generator=gen, device=DEVICE)
            noise = (torch.rand(b, generator=gen, device=DEVICE),
                     0.2 + 0.8 * torch.rand(b, generator=gen, device=DEVICE),
                     torch.randn(b, 4, base.d_a, generator=gen, device=DEVICE))
            batches.append((tuple(x[idx] for x in train), noise))
        # Independent full held-out batch gradient; it never enters adaptation.
        p0 = start.lora_parameters()
        test_metrics = evaluate(start, teacher, test)
        targets = {}
        for k, v in test_metrics.items():
            targets[k] = vector(torch.autograd.grad(v, p0, retain_graph=True, allow_unused=True), p0)
        del test_metrics
        for method in methods:
            model = copy.deepcopy(start)
            params = model.lora_parameters()
            opt = torch.optim.AdamW(params, lr=0.0022, weight_decay=1e-4)
            row = {"method": method, "seed": seed}
            for step, (batch, noise) in enumerate(batches):
                loss = losses(model, teacher, batch, method, noise, permutation)
                opt.zero_grad()
                loss.backward()
                if step == 0:
                    grad = vector([p.grad for p in params], params)
                    norm = grad.norm().clamp_min(1e-12)
                    row["initial_train_grad_norm"] = float(norm)
                    row["heldout_gradient_cosine"] = {
                        k: float((grad @ t) / (norm * t.norm()).clamp_min(1e-12)) for k, t in targets.items()}
                    # Evaluate one fixed-length step without changing the optimizer trajectory.
                    probe = copy.deepcopy(model)
                    with torch.no_grad():
                        for dst, src in zip(probe.lora_parameters(), params):
                            if src.grad is not None:
                                dst.add_(src.grad, alpha=-0.03 / float(norm))
                        new = floats(evaluate(probe, teacher, test))
                    row["equal_step_delta_mse"] = {k: v - reference[k] for k, v in new.items()}
                    del probe
                torch.nn.utils.clip_grad_norm_(params, 2.0)
                opt.step()
            with torch.no_grad():
                row.update(floats(evaluate(model, teacher, test)))
                row.update(closed(model, task, encoder, 1))
            rows.append(row)
        print(task, "finished paired seed", seed, flush=True)
    return dict(initial=reference, teacher=teacher_success, rows=rows)


def run():
    t0 = time.monotonic()
    data = dict(date_local="2026-12-06", torch=str(torch.__version__), device=torch.cuda.get_device_name(),
                config=CONFIG, methods=METHODS,
                definitions={"SG1": "World weight 1, action input detached.",
                             "E2E1": "World weight 1, action input attached; same forward graph and losses as SG1.",
                             "SG012": "World weight 0.12, action input detached.",
                             "PAW_low": "SG012 plus 1.4 times original teacher JVP penalty, sigma in [.05,.25].",
                             "PAW_high": "Same penalty, sigma in [.80,1].",
                             "PAW_rotated_high": "PAW_high with residual channel permutation shared across all seeds and steps; additional latent gradient norm matched to genuine JVP on the same batch.",
                             "teacher_plan_action_mse": "16-step frozen teacher endpoint with student versus teacher plan, paired same h and action noise.",
                             "heldout_gradient_cosine": "Before adaptation, cosine of combined first-minibatch training gradient with each independent test metric gradient in trainable parameter coordinates.",
                             "equal_step_delta_mse": "Realized change on the same independent test bank after subtracting 0.03 times the unit training gradient, before any AdamW step."},
                sampling="Fixed histories of base-student rollouts. Train and test use 64 disjoint initial-scene/noise trajectories, seeds 4501 and 8901, sampled uniformly across available history windows. Paired method RNG and initial rank-4 LoRA by adaptation seed; same pretraining once per task. Closed loop uses separate fixed 96-episode ID and OOD banks.",
                source_sha256={name: hashlib.sha256((SOURCE / "src" / name).read_bytes()).hexdigest()
                               for name in ("wam_pipeline.py", "models.py", "envs.py")}, tasks={})
    if OUTPUT.exists():
        previous = json.loads(OUTPUT.read_text(encoding="utf-8"))
        for section in ("original_budget_pretraining", "original_budget_adaptation"):
            if section in previous:
                data[section] = previous[section]
    for task in TASKS:
        data["tasks"][task] = run_task(task)
        data["test_runtime_seconds"] = time.monotonic() - t0
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        tmp = OUTPUT.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(OUTPUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("prepare", "test", "prepare-reference", "test-reference"), required=True)
    phase = parser.parse_args().phase
    if phase == "prepare":
        prepare()
    elif phase == "prepare-reference":
        CONFIG.update(teacher_steps=4800, base_steps=600, teacher_episodes=900,
                      base_episodes=140, pretrain_batch=256)
        reference_cache = PROJECT / "work/wam_reference"
        for task in TASKS:
            t0 = time.monotonic()
            prepare((task,), cache=reference_cache)
            teacher, base = load_models(task, reference_cache)
            encoder = FrozenEntangledWorldEncoder(d_ctrl=10, d_nuis=38, seed=42)
            scores = {}
            for label, model, n in (("teacher", teacher, 16), ("base", base, 1)):
                scores[label] = {}
                for name, ood in (("ID", False), ("OOD", True)):
                    scores[label][name] = rollout_wam_policy(
                        model, task, encoder, n_episodes=160, seed=5000 + 50 * ood, device=DEVICE,
                        ood=ood, vid_steps=n, act_steps=n)["success_rate"]
            print(task, "reference", scores, flush=True)
            if OUTPUT.exists():
                data = json.loads(OUTPUT.read_text(encoding="utf-8"))
            else:
                OUTPUT.parent.mkdir(parents=True, exist_ok=True)
                data = dict(date_local="2026-12-06", torch=str(torch.__version__),
                            device=torch.cuda.get_device_name(), tasks={})
            records = data.setdefault("original_budget_pretraining", {})
            records[task] = dict(teacher_steps=4800, base_steps=600, batch=256, expert_episodes=900,
                                 narrow_expert_episodes=140, teacher_seed=11, base_seed=22,
                                 encoder_seed=42, full_dataset_seed=101, narrow_dataset_seed=202,
                                 evaluation_episodes=160, evaluation_seed_id=5000,
                                 evaluation_seed_ood=5050, success=scores,
                                 runtime_seconds=time.monotonic() - t0)
            tmp = OUTPUT.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            tmp.replace(OUTPUT)
    elif phase == "test-reference":
        cache = PROJECT / "work/wam_reference"
        methods = ("SG012", "PAW_high", "PAW_rotated_high", "SG1", "E2E1")
        t0 = time.monotonic()
        for task in TASKS:
            results = run_task(task, cache=cache, methods=methods)
            data = json.loads(OUTPUT.read_text(encoding="utf-8"))
            section = data.setdefault("original_budget_adaptation", dict(
                date="2026-12-06", methods=methods, adaptation_seeds=[0, 1, 2], steps=20, batch_size=48,
                adaptation_optimizer="AdamW(lr=.0022,weight_decay=.0001), clip global grad norm 2.",
                rank=4, train_bank_seed=4501, test_bank_seed=8901, closed_loop_id_seed=3910,
                closed_loop_ood_seed=3960, episodes_per_bank=96, tasks={}))
            section["tasks"][task] = results
            section["tasks"][task]["checkpoint_sha256"] = hashlib.sha256((cache / (task + ".pt")).read_bytes()).hexdigest()
            section["runtime_seconds"] = time.monotonic() - t0
            tmp = OUTPUT.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            tmp.replace(OUTPUT)
    else:
        run()
