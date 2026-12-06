"""Pinned AG News split, causal prompts and next-token scoring for both experiments."""

import csv
import hashlib
import html
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F


MODEL_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
Q = 0.2
N_CLASSES = 4
LETTERS = "ABCD"
REMAPPED = (1, 2, 3, 0)  # original class -> letter index on the unseen codebook
TOPICS = ("World", "Sports", "Business", "Science and Technology")


def load_bundle(model_path, device="cuda", dtype=torch.bfloat16):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    tokens = [tokenizer.encode(" " + x, add_special_tokens=False) for x in LETTERS]
    assert all(len(x) == 1 for x in tokens) and len(set(x[0] for x in tokens)) == 4
    for letter, token in zip(LETTERS, tokens):
        assert tokenizer.encode("Answer: " + letter, add_special_tokens=False) == (
            tokenizer.encode("Answer:", add_special_tokens=False) + token)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path), dtype=dtype, attn_implementation="sdpa",
        local_files_only=True, use_safetensors=True, trust_remote_code=False)
    model = model.to(device).eval().requires_grad_(False)
    model.config.use_cache = False
    return model, tokenizer, torch.tensor([t[0] for t in tokens], device=device)


def _read_csv(path):
    classes = [[] for _ in TOPICS]
    seen = set()
    with Path(path).open(encoding="utf8", newline="") as file:
        for label, title, description in csv.reader(file):
            article = " ".join(html.unescape(title + " " + description).split())
            key = article.casefold()
            if key not in seen:
                classes[int(label) - 1].append(article)
                seen.add(key)
    return classes


def news_pools(data_dir, tokenizer):
    training, heldout = [_read_csv(Path(data_dir) / name) for name in ("train.csv", "test.csv")]
    seen_test = {s.casefold() for articles in heldout for s in articles}
    rng = random.Random(6719)
    splits = {key: [] for key in ("cal", "train", "test", "remap")}

    def header(order):
        entries = [None] * N_CLASSES
        for topic, code in enumerate(order):
            entries[code] = LETTERS[code] + " = " + TOPICS[topic]
        return "Classify the news article. " + ", ".join(entries) + ".\nArticle:"

    prefix, alternate, suffix = [tokenizer.encode(s, add_special_tokens=False) for s in
                                 (header(range(N_CLASSES)), header(REMAPPED), "\nAnswer:")]
    room = 96 - max(len(prefix), len(alternate)) - len(suffix)
    assert room >= 40
    for cls, (train, test) in enumerate(zip(training, heldout)):
        train = [s for s in train if s.casefold() not in seen_test]
        rng.shuffle(train)
        rng.shuffle(test)
        for name, articles in (("cal", train[:160]), ("train", train[160:1184]), ("test", test[:64])):
            assert len(articles) == {"cal":160, "train":1024, "test":64}[name]
            tokenized = tokenizer([" " + a for a in articles], add_special_tokens=False,
                                  truncation=True, max_length=room)["input_ids"]
            for a in tokenized:
                splits[name].append((prefix + a + suffix, cls))
                if name == "test":
                    splits["remap"].append((alternate + a + suffix, REMAPPED[cls]))
    return splits


def stratified(pool, per_class, seed):
    rng = random.Random(int(seed))
    sample = []
    for i in range(N_CLASSES):
        sample.extend(rng.sample([row for row in pool if row[1] == i], per_class))
    rng.shuffle(sample)
    return sample


def pack(rows, device):
    lengths = torch.tensor([len(ids) for ids, _ in rows], dtype=torch.long)
    ids = torch.zeros(len(rows), int(lengths.max()), dtype=torch.long)
    for i, (tokens, _) in enumerate(rows):
        ids[i, :len(tokens)] = torch.tensor(tokens)
    mask = torch.arange(ids.shape[1])[None, :] < lengths[:, None]
    y = torch.tensor([label for _, label in rows], dtype=torch.long)
    return ids.to(device), mask.long().to(device), y.to(device)


def last_logits(model, ids, mask):
    hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    idx = torch.arange(len(ids), device=ids.device)
    return model.lm_head(hidden[idx, mask.sum(1) - 1]).float()


@torch.no_grad()
def evaluate(model, rows, choice_ids, batch_size=16, remapped=False, keep_items=False):
    values = []
    for start in range(0, len(rows), batch_size):
        ids, mask, y = pack(rows[start:start+batch_size], choice_ids.device)
        logits = last_logits(model, ids, mask)
        four = logits[:, choice_ids]
        gold = choice_ids[y]
        nll = F.cross_entropy(logits, gold, reduction="none")
        data = torch.stack((y, nll, four.argmax(1) == y, logits.argmax(1) == gold,
                            torch.isin(logits.argmax(1), choice_ids)), dim=1)
        values.append(data.cpu().double())
    metrics = torch.cat(values)
    names = ("nll", "choice_acc", "greedy_acc", "valid_letter")
    semantic = (metrics[:, 0] - 1) % 4 if remapped else metrics[:, 0]
    groups = {"all": torch.ones(len(metrics), dtype=torch.bool),
              "major": semantic < 2, "minor": semantic >= 2}
    output = {key: dict(zip(names, metrics[select, 1:].mean(0).tolist()))
              for key, select in groups.items()}
    if keep_items:
        output["items"] = {name: metrics[:, i+1].tolist() for i, name in enumerate(names)}
    return output


def split_hash(rows):
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode("ascii")).hexdigest()
