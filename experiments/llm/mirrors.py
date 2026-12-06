"""A rank-two, matched-SGD intervention in the penultimate Qwen V projection."""

import argparse
import json
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
import transformers
from torch.nn import functional as F

from ..geometry import frames_for_step, slope
from .common import MODEL_REVISION, Q, last_logits, load_bundle, news_pools, pack, split_hash, stratified


RANK = 2
LR = .02
SEEDS = range(311, 316)
STEPS = 8
OBSERVED = (1, 8)
METRICS = ("nll", "four_nll", "choice_acc", "greedy_acc", "valid_letter")


@dataclass
class Batch:
    hidden: torch.Tensor
    kwargs: list
    last: torch.Tensor
    y: torch.Tensor


class Tail:
    """Cache only the frozen prefix. Both full decoder blocks and the LM head stay live."""

    def __init__(self, model, choice_ids):
        self.model = model
        self.choice = choice_ids
        self.layers = list(model.model.layers[-2:])
        self.value = self.layers[0].self_attn.v_proj
        self.native_difference = 0.

    def logits(self, batch):
        x = batch.hidden
        for layer, kwargs in zip(self.layers, batch.kwargs):
            x = layer(x, **kwargs)
        rows = torch.arange(len(x), device=x.device)
        x = self.model.model.norm(x)[rows, batch.last]
        return self.model.lm_head(x).float()

    @torch.no_grad()
    def cache(self, dataset, batch_size):
        batches = []
        for offset in range(0, len(dataset), batch_size):
            ids, mask, labels = pack(dataset[offset:offset + batch_size], self.choice.device)
            hidden = []
            kwargs = []

            def capture(module, args, named):
                if not hidden:
                    hidden.append(args[0].detach())
                kwargs.append(dict(named))

            handles = [layer.register_forward_pre_hook(capture, with_kwargs=True)
                       for layer in self.layers]
            try:
                native = last_logits(self.model, ids, mask)
            finally:
                for handle in handles:
                    handle.remove()
            batch = Batch(hidden[0], kwargs, mask.sum(1) - 1, labels)
            if offset == 0:
                cached = self.logits(batch)
                self.native_difference = max(self.native_difference, (native-cached).abs().max().item())
                torch.testing.assert_close(native, cached, rtol=1e-6, atol=2e-5)
            batches.append(batch)
        return batches

    def backward(self, batches, minority_only=False):
        minority = sum(int((b.y >= 2).sum()) for b in batches)
        majority = sum(len(b.y) for b in batches) - minority
        if not minority or (not minority_only and not majority):
            raise ValueError("Missing samples for the requested gradient.")
        for batch in batches:
            loss = F.cross_entropy(self.logits(batch), self.choice[batch.y], reduction="none")
            if minority_only:
                assert (batch.y >= 2).all()
                scalar = loss.sum() / minority
            else:
                per_sample = torch.where(batch.y >= 2, Q / minority, (1 - Q) / majority)
                scalar = (per_sample * loss).sum()
            scalar.backward()

    def gradient(self, batches, minority_only=False):
        weight = self.value.weight
        weight.requires_grad_(True)
        try:
            self.backward(batches, minority_only)
            return weight.grad.detach().clone()
        finally:
            weight.grad = None
            weight.requires_grad_(False)

    @contextmanager
    def adapter(self, frame):
        a = frame.T.contiguous().clone().requires_grad_()
        b = self.value.weight.new_zeros((self.value.out_features, RANK), requires_grad=True)

        def update(module, args, out):
            return out + F.linear(F.linear(args[0], a), b)

        hook = self.value.register_forward_hook(update)
        try:
            yield a, b
        finally:
            hook.remove()

    @torch.no_grad()
    def scores(self, batches):
        result = []
        for batch in batches:
            logits = self.logits(batch).double()
            gold = self.choice[batch.y]
            four = logits[:, self.choice]
            greedy = logits.argmax(1)
            result.append(torch.stack((batch.y, F.cross_entropy(logits, gold, reduction="none"),
                                       F.cross_entropy(four, batch.y, reduction="none"),
                                       four.argmax(1) == batch.y, greedy == gold,
                                       torch.isin(greedy, self.choice)), dim=1).cpu())
        return torch.cat(result)


def group_metrics(scores):
    labels = scores[:, 0]
    masks = {"all": labels >= 0, "major": labels < 2, "minor": labels >= 2}
    result = {name: dict(zip(METRICS, scores[mask, 1:].mean(0).tolist()))
              for name, mask in masks.items()}
    result["weighted_nll"] = (1 - Q) * result["major"]["nll"] + Q * result["minor"]["nll"]
    return result


def prepare_frames(joint, calibration, seed):
    # Double precision on the host avoids GPU-dependent eigensolver selection.
    g, m = joint.cpu().double(), calibration.cpu().double()
    frames = frames_for_step(g, m, RANK)
    rng = torch.Generator().manual_seed(seed + 43100)
    frames["random"] = torch.linalg.qr(torch.randn(g.shape[1], RANK, dtype=g.dtype,
                                                  generator=rng))[0]
    return {name: frame.to(joint).contiguous() for name, frame in frames.items()}


def fit_arm(tail, frame, joint, calibration, training, testing, base_train, name):
    g, m, u = joint.double(), calibration.double(), frame.double()
    prediction = slope(m, g, u)
    budget = slope(g, g, u)
    diagnostics = dict(budget=budget, forecast_minority_gain=LR * prediction)
    history = {}
    observed = {}
    max_step = STEPS if name in ("plus", "minus") else 1
    with tail.adapter(frame) as (a, b):
        optimizer = torch.optim.SGD([a, b], lr=LR)
        for step in range(1, max_step + 1):
            optimizer.zero_grad(set_to_none=True)
            tail.backward(training[step-1])
            if step == 1:
                expected = g @ u
                grad_difference = (b.grad.double()-expected).norm() / expected.norm()
                diagnostics["relative_first_factor_grad_error"] = grad_difference.item()
                if a.grad.count_nonzero().item() or grad_difference > 2e-4:
                    raise AssertionError("The real SGD factor gradient disagrees with its projection.")
            optimizer.step()
            if step in OBSERVED:
                observed[step] = tail.scores(testing)
                history[step] = group_metrics(observed[step])
            if step == 1:
                diagnostics["actual_step_norm"] = (b.detach().double() @ a.detach().double()).norm().item()
                train_loss = group_metrics(tail.scores(training[0]))["weighted_nll"]
                diagnostics["observed_train_joint_gain"] = base_train - train_loss
    return {"diagnostics": diagnostics, "test": history}, observed


def run_seed(tail, pools, testing, seed, batch_size):
    calibration_rows = [r for r in stratified(pools["cal"], 16, seed) if r[1] >= 2]
    # Each step uses a fresh deterministic stratified draw. Across steps a row can recur.
    train_rows = [stratified(pools["train"], 8, 100 * seed + step) for step in range(STEPS)]
    calibration = tail.gradient(tail.cache(calibration_rows, batch_size), minority_only=True)
    batches = [tail.cache(rows, batch_size) for rows in train_rows]
    joint = tail.gradient(batches[0])
    frames = prepare_frames(joint, calibration, seed)
    base_train = group_metrics(tail.scores(batches[0]))["weighted_nll"]
    arms, measured = {}, {}
    for name, frame in frames.items():
        arms[name], measured[name] = fit_arm(tail, frame, joint, calibration, batches, testing,
                                             base_train, name)
    plus, minus = [arms[name]["diagnostics"] for name in ("plus", "minus")]
    for field in ("budget", "actual_step_norm"):
        if abs(plus[field] - minus[field]) > 3e-5 * max(plus[field], minus[field]):
            raise AssertionError(f"The implemented mirror pair failed to match {field}.")
    contrasts = {}
    for step in OBSERVED:
        p, n = measured["plus"][step], measured["minus"][step]
        diff = (n-p)[p[:, 0] >= 2, 1]
        contrasts[step] = dict(mean_minus_plus_nll=diff.mean().item(),
                               fraction_examples_favoring_plus=(diff > 0).double().mean().item(),
                               example_nll_differences=diff.tolist())
    return dict(seed=seed, calibration_hash=split_hash(calibration_rows),
                training_hashes=[split_hash(rows) for rows in train_rows],
                initial_train_joint_nll=base_train, joint_norm=joint.double().norm().item(),
                arms=arms, paired_test_minor=contrasts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/llm_mirrors.json"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--smoke", action="store_true", help="Check the training pool only, without saving.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(613)
    model, tokenizer, choice = load_bundle(args.model, args.device, dtype=torch.float32)
    pools = news_pools(args.data, tokenizer)
    tail = Tail(model, choice)
    if args.smoke:
        training = tail.cache(stratified(pools["train"], 2, 911), args.batch_size)
        calibration = tail.cache([r for r in stratified(pools["cal"], 2, 911) if r[1] >= 2],
                                 args.batch_size)
        g = tail.gradient(training)
        m = tail.gradient(calibration, minority_only=True)
        f = prepare_frames(g, m, 911)["top"]
        loss = group_metrics(tail.scores(training))["weighted_nll"]
        outcome, _ = fit_arm(tail, f, g, m, [training], training, loss, "top")
        print("Smoke:", outcome, "native error", tail.native_difference, flush=True)
        return
    start = time.perf_counter()
    testing = tail.cache(pools["test"], args.batch_size)
    result = dict(model_revision=MODEL_REVISION, model_type=model.config.model_type,
                  model_dimensions=[model.config.num_hidden_layers, model.config.hidden_size],
                  layer=f"model.layers.{len(model.model.layers)-2}.self_attn.v_proj",
                  weight_shape=list(tail.value.weight.shape), dtype=str(tail.value.weight.dtype),
                  torch=torch.__version__, transformers=transformers.__version__,
                  device=(torch.cuda.get_device_name(choice.device) if choice.is_cuda else "cpu"),
                  tf32=False, rank=RANK, scale=1., optimizer="SGD", lr=LR, group_weight=Q,
                  steps=STEPS, microbatch=args.batch_size, seeds=list(SEEDS), choice_ids=choice.tolist(),
                  test_fingerprint=split_hash(pools["test"]), baseline=group_metrics(tail.scores(testing)),
                  runs=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        run = run_seed(tail, pools, testing, seed, args.batch_size)
        result["runs"].append(run)
        result.update(max_native_cache_logit_error=tail.native_difference,
                      elapsed_seconds=time.perf_counter()-start)
        temporary = args.output.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
        temporary.replace(args.output)
        print(f"Seed {seed} done in {result['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
