"""Compare equal-budget first steps on Gemini's small, pretrained WAMs.

First run experiments/wam_local.py --phase prepare to create the checkpoints.
With the same Python environment, run python experiments/wam_mirrors.py.
The experiment uses the CPU and fresh, disjoint expert trajectories for each
training, calibration and test batch. The six cohorts share pretrained weights.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

sys.dont_write_bytecode = True
from geometry import frames_for_step, slope

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get('GEMINI_WAM_ROOT', str(
    Path.home() / '.gemini/antigravity/scratch/paw_wam_research')))
sys.path.insert(0, str(SOURCE))
from src.envs import BimanualObstacleHandoverEnv, FrozenEntangledWorldEncoder, PrecisionSlotCabinetEnv
from src.models import DualStreamWAM, pseudo_huber
from src.wam_pipeline import collect_expert_dataset, rollout_wam_policy


def cohort(task, encoder, base, teacher, seed, n):
    data = collect_expert_dataset(task, encoder, n_episodes=n, seed=seed)
    # Gemini concatenates windows in time-major order. Use just one random
    # window per episode, preserving the full range of phases in expectation.
    rng = np.random.default_rng(seed + 80000)
    ids = np.arange(n) + n * rng.integers(len(data['hist_za']) // n, size=n)
    h = torch.from_numpy(data['hist_za'][ids])
    expert = torch.from_numpy(data['fut_a'][ids])
    gen = torch.Generator().manual_seed(seed + 19000)
    ev = torch.randn((n, 4, base.d_z), generator=gen)
    ea = torch.randn((n, 4, base.d_a), generator=gen)
    features = []
    handle = base.vid_out_head.register_forward_pre_hook(
        lambda module, inputs: features.append(inputs[0].detach()))
    try:
        with torch.no_grad():
            z0 = base.sample_world_plan(h, ev)
    finally:
        handle.remove()
    with torch.no_grad():
        zt = teacher.sample_world_plan(h, ev, n_steps=16)
    return dict(h=h, ea=ea, ev=ev, z0=z0, zt=zt, features=features[0],
                expert=expert, physical=data['fut_sc'][ids])


def tangent(teacher, data, error):
    ones = torch.ones(len(error))
    def velocity(z):
        return teacher.predict_act_velocity(data['ea'], ones, data['h'], z)
    return torch.func.jvp(velocity, (data['zt'],), (error,))[1]


def weight_gradient(batch, criterion, model=None):
    z = batch['z0'].detach().requires_grad_()
    error = z - batch['zt']
    if criterion == 'world':
        loss = pseudo_huber(error).mean()
    elif criterion == 'pull':
        loss = .5 * tangent(model, batch, error).square().mean()
    else:
        prediction = model.sample_action_chunk(batch['h'], z, batch['ea'])
        loss = (prediction - batch['expert']).square().mean()
    dz, = torch.autograd.grad(loss, z)
    # One Euler step at sigma=1 gives z = noise - H W.T - bias.
    return -dz.flatten(0, 1).T @ batch['features'].flatten(0, 1)


def metrics(teacher, base, encoder, data, z, teacher_target, ctrl):
    with torch.no_grad():
        h, ea = data['h'], data['ea']
        drift = teacher.sample_action_chunk(h, z, ea, n_steps=16) - teacher_target
        imitation = base.sample_action_chunk(h, z, ea) - data['expert']
        control, _ = encoder.decode_np(z.numpy())
        return dict(world=float(pseudo_huber(z - data['zt']).double().mean()),
                    local_pull=float(.5 * tangent(teacher, data, z-data['zt']).double().square().mean()),
                    teacher16=float(drift.double().square().mean()),
                    expert_action=float(imitation.double().square().mean()),
                    physical=float(np.mean((control[..., ctrl] - data['physical'][..., ctrl])**2)))


@torch.no_grad()
def rollout_flags(model, task, encoder, seed, ood):
    # Keep Gemini's original dynamics, horizon and noise schedule. Capture its
    # per-episode success checks to distinguish rescues from losses on a pair.
    flags = np.zeros(160, dtype=bool)
    env = PrecisionSlotCabinetEnv if task == 'cabinet' else BimanualObstacleHandoverEnv
    check = env.check_success

    def record(instance, state):
        success = check(instance, state)
        flags[:] |= success
        return success

    with patch.object(env, 'check_success', record):
        result = rollout_wam_policy(model, task, encoder, len(flags), seed, torch.device('cpu'), ood=ood)
    assert float(flags.mean()) == result['success_rate']
    return flags


def run(task, teacher, base, encoder, seed, reference):
    train, cal, test = [cohort(task, encoder, base, teacher, seed + offset, n)
                        for offset, n in [(0, 80), (1000, 80), (2000, 128)]]
    g = weight_gradient(train, 'world')
    cg = weight_gradient(cal, 'pull', teacher)
    frames = frames_for_step(g, cg, 2)
    # For the new reference-budget cohort, predict the expert ordering on
    # these already selected mirrors using an independent expert calibration
    # batch; do not use it to select frames or change the update.
    expert_gradient = None
    if reference:
        expert_cal = cohort(task, encoder, base, teacher, seed + 3000, 128)
        expert_gradient = weight_gradient(expert_cal, 'expert', base)
    # Choose this step length on the training set before evaluating either arm.
    target_norm = .005 * base.vid_out_head.base.weight.norm().item()
    eta = target_norm / (g @ frames['plus']).norm().item()
    ctrl = [4, 5, 6, 8, 9] if task == 'cabinet' else [0, 1, 2, 3, 4, 5, 7, 9]
    with torch.no_grad():
        teacher_target = teacher.sample_action_chunk(test['h'], test['zt'], test['ea'], n_steps=16)
        train_base = float(pseudo_huber(train['z0'] - train['zt']).double().mean())
    before = metrics(teacher, base, encoder, test, test['z0'], teacher_target, ctrl)
    arms, evaluations = {}, {}
    if reference:
        evaluations['start'] = [rollout_flags(base, task, encoder, seed + 4000 + k * 1000, bool(k))
                                for k in range(2)]
    for arm in ('plus', 'minus'):
        frame = frames[arm]
        dw = -eta * (g @ frame) @ frame.T
        with torch.no_grad():
            updated_train = train['z0'] - train['features'] @ dw.T
            train_loss = float(pseudo_huber(updated_train - train['zt']).double().mean())
            new_z = test['z0'] - test['features'] @ dw.T
        arms[arm] = dict(predicted_train_gain=eta*slope(g, g, frame),
                         predicted_pull_gain=eta*slope(cg, g, frame),
                         actual_train_gain=train_base-train_loss, displacement=dw.norm().item(),
                         test=metrics(teacher, base, encoder, test, new_z, teacher_target, ctrl))
        if reference:
            arms[arm]['predicted_expert_gain'] = eta*slope(expert_gradient, g, frame)
            weight = base.vid_out_head.base.weight
            original = weight.detach().clone()
            try:
                with torch.no_grad():
                    weight.copy_(original + dw)
                    direct = base.sample_world_plan(test['h'][:4], test['ev'][:4])
                    torch.testing.assert_close(direct, new_z[:4], rtol=2e-5, atol=2e-5)
                evaluations[arm] = [rollout_flags(base, task, encoder, seed + 4000 + k * 1000, bool(k))
                                    for k in range(2)]
            finally:
                with torch.no_grad():
                    weight.copy_(original)
    row = dict(task=task, cohort_seed=seed, before=before, arms=arms)
    if reference:
        row['rollouts'] = {}
        for k, label in enumerate(('ID', 'OOD')):
            start, plus, minus = [evaluations[name][k] for name in ('start','plus','minus')]
            row['rollouts'][label] = dict(n=len(plus), start=int(start.sum()), plus=int(plus.sum()),
                  minus=int(minus.sum()), plus_only=int((plus & ~minus).sum()),
                  minus_only=int((minus & ~plus).sum()))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', action='store_true',
                        help='Use full-pretraining-budget checkpoints and fresh cohorts.')
    parser.add_argument('--task', choices=['both', 'cabinet', 'handover'], default='both',
                        help='A single task writes a separate result so reference jobs may run independently.')
    args = parser.parse_args()
    torch.set_num_threads(2)
    encoder = FrozenEntangledWorldEncoder(d_ctrl=10, d_nuis=38, seed=42)
    rows, hashes = [], {}
    tasks = ('cabinet', 'handover') if args.task == 'both' else (args.task,)
    checkpoint_dir = 'wam_reference' if args.reference else 'wam_local'
    seed_start = 74001 if args.reference else 26001
    for task in tasks:
        path = PROJECT / 'work' / checkpoint_dir / (task + '.pt')
        hashes[task] = hashlib.sha256(path.read_bytes()).hexdigest()
        weights = torch.load(path, map_location='cpu', weights_only=True)
        models = {}
        for key in ('base', 'teacher'):
            model = DualStreamWAM(d_model=192, n_heads=4, n_layers=4)
            model.load_state_dict(weights[key])
            models[key] = model.eval().requires_grad_(False)
        for seed in range(seed_start, seed_start + 6):
            rows.append(run(task, models['teacher'], models['base'], encoder, seed, args.reference))
        print('Finished', task, flush=True)
    summary = {}
    for task in tasks:
        subset = [row for row in rows if row['task'] == task]
        task_summary = {}
        for metric in subset[0]['before']:
            a = np.array([[r['before'][metric], r['arms']['plus']['test'][metric],
                           r['arms']['minus']['test'][metric]] for r in subset])
            task_summary[metric] = dict(before_plus_minus=a.mean(axis=0).tolist(),
                predicted_plus_wins=int(np.sum(a[:,1] < a[:,2])),
                plus_better_than_start=int(np.sum(a[:,1] < a[:,0])),
                minus_better_than_start=int(np.sum(a[:,2] < a[:,0])))
        summary[task] = task_summary
        if args.reference:
            correct = []
            for row in subset:
                plus, minus = row['arms']['plus'], row['arms']['minus']
                pred = plus['predicted_expert_gain'] - minus['predicted_expert_gain']
                obs = minus['test']['expert_action'] - plus['test']['expert_action']
                correct.append(float(pred * obs) > 0)
            task_summary['expert_calibration_correct'] = sum(correct)
            task_summary['rollouts'] = {
                split: {key: sum(r['rollouts'][split][key] for r in subset)
                        for key in subset[0]['rollouts'][split]} for split in ('ID', 'OOD')}
    result = dict(checkpoint_sha256=hashes, summary=summary, rows=rows,
                  config=dict(checkpoint_dir=checkpoint_dir, rank=2, relative_weight_displacement=.005,
                              rank_layer='vid_out_head.base.weight', sigma=1,
                              training_criterion='world pseudo-Huber',
                              calibration_criterion='one-step teacher velocity tangent squared',
                              n_train_cal_test=[80,80,128], independent_windows_per_trajectory=1))
    filename = 'wam_mirrors' + ('_reference' if args.reference else '')
    if args.task != 'both':
        filename += '_' + args.task
    out = PROJECT/'results'/(filename + '.json')
    tmp = out.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(out)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
