"""Save all fork-only predictions, then evaluate them in a separate invocation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.func import functional_call, grad, jvp

from .depth_eval import HORIZONS, aggregate, evaluate_run, score_events
from .depth_forecast import LayerProbe
from .depth_task import LR, checkpoint, make_split


ROOT = Path(__file__).resolve().parents[1]
SEEDS = tuple(range(8201, 8209))
ARCHS = ('plain', 'residual')
ARMS = ('balanced', 'favor', 'slow', 'fast', 'switch')
STEPS = 32


def schedule(arm, step):
    lr = {'slow': 0.02, 'fast': 0.16}.get(arm, LR)
    if arm == 'balanced':
        p = 0.5
    elif arm == 'switch' and step >= 9:
        p = 0.05
    else:
        p = 0.95
    return lr, p


def filehash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    names = ('depth_protocol.md', 'depth_task.py', 'depth_forecast.py', 'depth_eval.py',
             'depth_run.py')
    return {name: filehash(ROOT / 'experiments' / name) for name in names}


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, separators=(',', ':'), allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def params_of(net):
    return {k: v.detach().clone() for k, v in net.named_parameters()}


def fingerprint(params):
    digest = hashlib.sha256()
    for key, tensor in params.items():
        digest.update(key.encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


class Hidden(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, x):
        return self.network.features(x)


def probe_at(net, seed, independent_test=False):
    hidden = Hidden(net)
    def features(params, x):
        return functional_call(hidden, {'network.' + k: v for k, v in params.items()}, (x,))
    if independent_test:
        return LayerProbe(features, make_split(740000 + seed, 512), make_split(750000 + seed, 1024))
    return LayerProbe(features, make_split(720000 + seed, 384), make_split(730000 + seed, 384))


def fork_derivatives(net, data, params, probe):
    x, y = data
    def component(p, i):
        return -LR * (functional_call(net, p, (x,))[:, i] - y[:, i]).square().mean()
    fields = [grad(lambda p, i=i: component(p, i)) for i in range(2)]
    velocities = [field(params) for field in fields]
    linear = torch.stack([probe.jvp(params, v) for v in velocities])
    # Index order: current update field i acting on the earlier displacement j.
    bending = torch.stack([torch.stack([
        probe.jvp(params, jvp(field, (params,), (v,))[1]) for v in velocities
    ]) for field in fields])
    diagonal = [probe.directional_second(params, v) for v in velocities]
    added = {k: velocities[0][k] + velocities[1][k] for k in params}
    mixed = (probe.directional_second(params, added) - sum(diagonal)) / 2
    curvature = torch.stack([torch.stack([diagonal[0], mixed]), torch.stack([mixed, diagonal[1]])])
    return tuple(a.detach().numpy() for a in (linear, bending, curvature))


def predict(arm, linear, bending, curvature):
    methods = {m: [np.zeros((3, 2))] for m in ('first', 'scheduled', 'quadratic')}
    past = np.zeros(2)
    path_correction = np.zeros((3, 2))
    for t in range(1, STEPS + 1):
        lr, p = schedule(arm, t)
        now = lr / LR * np.array([p, 1 - p])
        path_correction += np.einsum('i,j,ijlf->lf', now, past, bending)
        past += now
        schedule_linear = np.einsum('i,ilf->lf', past, linear)
        if t == 1:
            first_velocity = schedule_linear.copy()
        methods['first'].append(t * first_velocity)
        methods['scheduled'].append(schedule_linear)
        methods['quadratic'].append(schedule_linear + path_correction
                                    + 0.5 * np.einsum('i,j,ijlf->lf', past, past, curvature))
    return {k: np.asarray(v).tolist() for k, v in methods.items()}


def forecasts(path):
    rows = []
    for arch in ARCHS:
        for seed in SEEDS:
            net, data = checkpoint(arch, seed)
            params = params_of(net)
            probe = probe_at(net, seed)
            derivatives = fork_derivatives(net, data, params, probe)
            warm_hash = fingerprint(params)
            for arm in ARMS:
                pred = predict(arm, *derivatives)
                rows.append(dict(arch=arch, seed=seed, arm=arm, checkpoint=warm_hash,
                                 predictions=pred,
                                 calls={k: score_events(v)['primary'] for k, v in pred.items()}))
        print('predicted', arch, flush=True)
    save(path, dict(torch=str(torch.__version__), seeds=SEEDS, source_sha256=sources(), runs=rows))
    print('sealed forecast SHA-256', filehash(path), flush=True)


def trajectory(net, data, params0, arm, calibration, test, first, base_cal, base_test):
    net.load_state_dict(params0)
    opt = torch.optim.SGD(net.parameters(), lr=LR)
    x, y = data
    delta = [torch.zeros_like(base_test).tolist()]
    diagnostics, train = {}, []
    for t in range(STEPS + 1):
        if t:
            lr, p = schedule(arm, t)
            opt.param_groups[0]['lr'] = lr
            opt.zero_grad(set_to_none=True)
            mse = (net(x) - y).square().mean(0)
            (p * mse[0] + (1 - p) * mse[1]).backward()
            opt.step()
        params = dict(net.named_parameters())
        with torch.no_grad():
            train.append((net(x) - y).square().mean(0).tolist())
            if t:
                actual = test.score(params) - base_test
                delta.append(actual.tolist())
            if t in HORIZONS:
                cal = calibration.score(params) - base_cal
                displacement = {k: v - params0[k] for k, v in params.items()}
                on_actual_path = calibration.jvp(params0, displacement)
                diagnostics[str(t)] = {
                    'test_minus_calibration': (actual - cal).tolist(),
                    'readout_nonlinearity': (cal - on_actual_path).tolist(),
                    'parameter_path_drift': (on_actual_path - torch.tensor(first[t],
                                                                          dtype=cal.dtype)).tolist(),
                }
    return dict(delta=delta, baseline_r2=base_test.tolist(), train_factor_mse=train,
                residual_components=diagnostics)


def verify(pred_path, outdir):
    saved = json.loads(pred_path.read_text(encoding='utf-8'))
    if saved['source_sha256'] != sources() or saved['torch'] != str(torch.__version__):
        raise ValueError('Prediction sources or runtime changed after sealing.')
    by_key = {(r['arch'], r['seed'], r['arm']): r for r in saved['runs']}
    if len(by_key) != len(ARCHS) * len(SEEDS) * len(ARMS):
        raise ValueError('Incomplete forecast set.')
    trajectories, assessments = [], []
    for arch in ARCHS:
        for seed in SEEDS:
            net, data = checkpoint(arch, seed)
            origin = params_of(net)
            warm_hash = fingerprint(origin)
            cal, test = probe_at(net, seed), probe_at(net, seed, independent_test=True)
            base_cal, base_test = cal.score(origin), test.score(origin)
            for arm in ARMS:
                record = by_key[arch, seed, arm]
                if warm_hash != record['checkpoint']:
                    raise ValueError('Checkpoint does not match the forecast.')
                pred = record['predictions']
                obs = trajectory(net, data, origin, arm, cal, test, pred['first'], base_cal, base_test)
                ids = dict(arch=arch, seed=seed, arm=arm)
                trajectories.append(dict(**ids, **obs))
                candidates = {**pred, 'zero': np.zeros_like(obs['delta'])}
                scores = {k: evaluate_run(v, obs['delta']) for k, v in candidates.items()}
                assessments.append(dict(**ids, scores=scores))
        print('evaluated', arch, flush=True)
    sha = filehash(pred_path)
    save(outdir / 'depth_trajectories.json', dict(forecast_sha256=sha, runs=trajectories))
    groups = {'all': assessments}
    groups.update({a: [r for r in assessments if r['arm'] == a] for a in ARMS})
    groups.update({a: [r for r in assessments if r['arch'] == a] for a in ARCHS})
    summary = {g: {m: aggregate([r['scores'][m] for r in group])
                   for m in ('first', 'scheduled', 'quadratic', 'zero')} for g, group in groups.items()}
    save(outdir / 'depth_scores.json', dict(forecast_sha256=sha, summary=summary))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('predict', 'evaluate'))
    parser.add_argument('--dir', type=Path, default=ROOT / 'results')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pred_path = args.dir / 'depth_predictions.json'
    if args.stage == 'predict':
        forecasts(pred_path)
    else:
        verify(pred_path, args.dir)
