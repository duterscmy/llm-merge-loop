#!/usr/bin/env python
"""Test-time adaptation of four scalars in looped Ouro-1.4B (proposals/test-time-adaptation-...md).

After loops 2 and 3 the state becomes u + s (u - h_prev) + b (X - u), rescaled to the RMS of u.
phi = (s2, b2, s3, b3) starts at zero for every document, takes one normalised gradient step on
the next-token loss of the 512-token prefix, and is then held fixed for the 512-token suffix.

  prepare  (CPU) sample and tokenise the articles, and pair the test articles by TF-IDF.
  check    zero calibration equals the official model; cached decoding; finite differences.
  dev      gradients, step sizes, the shared calibration, first-order prediction.
  oracle   how far the suffix loss can fall when phi is fitted to the suffix itself.
  test     the seven conditions on the test articles, with everything fixed from dev.
  cost     latency, throughput and memory at batch size 1.
  report   (CPU) collect all of it into one JSON file.

Every unit of work is cached under --work, so a job that runs out of time is simply resubmitted.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

PREFIX, LENGTH = 512, 1024
STEPS = (0.003, 0.01, 0.03, 0.05)
BOX = 0.05
EPS = 1e-8
VARIANTS = {  # which gradient entries move; "tied" uses one s and one b for both loops
    "joint": (1, 1, 1, 1), "step_only": (1, 0, 1, 0), "input_only": (0, 1, 0, 1), "tied": (1, 1, 1, 1)}


# ---------------------------------------------------------------- data

def prepare(args):
    import pyarrow.parquet as pq
    from sklearn.feature_extraction.text import TfidfVectorizer
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    table = pq.read_table(args.wiki, columns=["id", "title", "text"])
    order = list(range(len(table)))
    random.Random(args.seed).shuffle(order)
    rows, seen = [], set()
    for row in order:
        text = table["text"][row].as_py()
        digest = hashlib.sha256(text.encode()).hexdigest()
        if len(text) < 4 * LENGTH or digest in seen:
            continue
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) < LENGTH:
            continue
        seen.add(digest)
        rows.append({"id": table["id"][row].as_py(), "title": table["title"][row].as_py(), "start": 0,
                     "ids": ids[:LENGTH]})
        if len(rows) == args.dev + args.test:
            break
    ids = torch.tensor([row.pop("ids") for row in rows])
    test = ids[args.dev:]
    vectors = TfidfVectorizer().fit_transform(tokenizer.batch_decode(test[:, :PREFIX]))
    similarity = (vectors @ vectors.T).toarray()
    free = list(range(len(test)))
    random.Random(args.seed + 1).shuffle(free)
    pairs = []
    while free:
        i = free.pop(0)
        j = max(free, key=lambda k: similarity[i, k])
        free.remove(j)
        pairs.append((i, j, float(similarity[i, j])))
    shuffled = list(range(len(test)))
    random.Random(args.seed + 2).shuffle(shuffled)
    far = [(shuffled[k], shuffled[k + 1]) for k in range(0, len(shuffled), 2)]
    args.work.mkdir(parents=True, exist_ok=True)
    torch.save({"dev": ids[:args.dev], "test": test, "pairs": pairs, "random_pairs": far, "rows": rows,
                "seed": args.seed}, args.work / "data.pt")
    print(f"{len(ids)} articles, mean similarity of pairs {sum(p[2] for p in pairs) / len(pairs):.3f}")


# ---------------------------------------------------------------- model

def load(args, dtype=torch.float32):
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    if not hasattr(config, "pad_token_id"):  # newer transformers (5.27, in envs/vllm026) no longer give a default
        config.pad_token_id = None
    model = AutoModelForCausalLM.from_pretrained(args.model, config=config, torch_dtype=dtype, trust_remote_code=True,
                                                 attn_implementation="sdpa").cuda().eval()
    return model.requires_grad_(False)


class KeyValues:
    """Keys and values per (loop, layer). The official cache class does not load on transformers 4.54."""

    def __init__(self):
        self.slots = {}

    def update(self, keys, values, slot, _):
        if slot in self.slots:
            keys, values = (torch.cat([old, new], 2) for old, new in zip(self.slots[slot], (keys, values)))
        self.slots[slot] = keys, values
        return keys, values


def rms(x):
    return x.float().pow(2).mean(-1, keepdim=True).sqrt()


def mix(u, previous, x, s, b):
    """The calibrated state; exactly u when s = b = 0. s and b have one value per document."""
    dtype, u, s, b = u.dtype, u.float(), s[:, None, None], b[:, None, None]
    size = rms(u)
    x = x.float() * size / rms(x).clamp_min(EPS)
    v = u + s * (u - previous.float()) + b * (x - u)
    return (v * size / rms(v).clamp_min(EPS)).to(dtype)


def run(model, ids, phi=None, cache=None, start=0):
    """Last hidden state after four loops. phi: documents x 4, or None for the original model."""
    body = model.model
    x = body.embed_tokens(ids)
    position = torch.arange(start, start + ids.shape[1], device=ids.device)
    rotary = body.rotary_emb(x, position[None])
    state = x
    for loop in range(4):
        previous = state
        with torch.no_grad() if loop == 0 else contextlib.nullcontext():  # phi acts after loop 2
            for layer in body.layers:
                state = layer(state, attention_mask=None, position_ids=position[None], past_key_value=cache,
                              use_cache=cache is not None, cache_position=position,
                              position_embeddings=rotary, current_ut=loop)
            state = body.norm(state)
        if phi is not None and loop in (1, 2):
            state = mix(state, previous, x, phi[:, 2 * loop - 2], phi[:, 2 * loop - 1])
    return state


def nll(model, ids, phi, first, last):
    """Mean loss per document on tokens first..last-1, each predicted from everything before it."""
    hidden = run(model, ids[:, :last], phi)[:, first - 1:last - 1]
    logits = model.lm_head(hidden).float()
    loss = F.cross_entropy(logits.flatten(0, 1), ids[:, first:last].flatten(), reduction="none")
    return loss.view(len(ids), -1).mean(1)


def suffix(model, ids, phi, batch=8):
    """Suffix loss of every document under its own row of phi."""
    with torch.no_grad():
        return torch.cat([nll(model, ids[i:i + batch].cuda(), phi[i:i + batch].cuda(), PREFIX, LENGTH).cpu()
                          for i in range(0, len(ids), batch)])


def gradient(model, ids, phi, part):
    """Loss and gradient in phi per document, on the prefix or on the suffix."""
    first, last, batch = (1, PREFIX, 4) if part == "prefix" else (PREFIX, LENGTH, 2)
    losses, grads = [], []
    for i in range(0, len(ids), batch):
        leaf = phi[i:i + batch].cuda().float().clone().requires_grad_(True)
        loss = nll(model, ids[i:i + batch].cuda(), leaf, first, last)
        grads.append(torch.autograd.grad(loss.sum(), leaf)[0].cpu())
        losses.append(loss.detach().cpu())
    return torch.cat(losses), torch.cat(grads)


# ---------------------------------------------------------------- calibration

def project(phi, box=BOX):
    low = torch.tensor([-box, 0.0, -box, 0.0])
    return torch.minimum(torch.maximum(phi, low), torch.full((4,), box))


def direction(grad, variant="joint"):
    """Descent direction with its largest entry at 1, restricted to what the variant may move."""
    grad = grad * torch.tensor(VARIANTS[variant], dtype=grad.dtype)
    if variant == "tied":
        grad = (grad[:, :2] + grad[:, 2:]).repeat(1, 2)
    return -grad / (grad.abs().amax(1, keepdim=True) + EPS)


class Store:
    def __init__(self, path):
        self.path = path

    def __call__(self, name, compute):
        file = self.path / f"{name}.pt"
        if file.exists():
            return torch.load(file)
        started, value = time.time(), compute()
        torch.save(value, file.with_suffix(".tmp"))
        file.with_suffix(".tmp").rename(file)
        print(f"{name} done in {time.time() - started:.0f} s", flush=True)
        return value


def fit(model, ids, part, store, name, box=BOX, rounds=8, shared=False):
    """Projected normalised descent; the list of (phi, loss on ``part``) it visits, zero first."""
    phi, visited = torch.zeros(len(ids), 4), []
    for k in range(rounds + 1):
        loss, grad = store(f"{name}-{k}", lambda: gradient(model, ids, phi, part))
        visited.append((phi, loss))
        if shared:
            grad = grad.mean(0, keepdim=True).expand_as(grad)
        phi = project(phi + 0.6 * box / math.sqrt(k + 1) * direction(grad), box)
    return visited


# ---------------------------------------------------------------- stages

def check(args, store):
    data = torch.load(args.work / "data.pt")
    ids = data["dev"][:4].cuda()
    model = load(args)
    zero = torch.zeros(4, 4).cuda()
    result = {}
    with torch.no_grad():
        mine = model.lm_head(run(model, ids, zero))
        official = model(input_ids=ids, use_cache=False, exit_at_step=3).logits
        result["max_logit_difference_from_official"] = (mine - official).abs().max().item()
        default = model(input_ids=ids, use_cache=False).logits
        result["official_default_exit_differs"] = (default - official).abs().amax(-1).gt(1e-3).float().mean().item()
        del official, default
        # One prefill and one token at a time against a single full pass, with a non-zero phi.
        phi = torch.tensor([[-0.03, 0.02, 0.03, 0.01]]).cuda()
        whole = model.lm_head(run(model, ids[:1, :80], phi))
        cache = KeyValues()
        parts = [run(model, ids[:1, :64], phi, cache)]
        parts += [run(model, ids[:1, n:n + 1], phi, cache, n) for n in range(64, 80)]
        result["max_logit_difference_with_cache"] = (model.lm_head(torch.cat(parts, 1)) - whole).abs().max().item()
        # A different suffix must not change the distribution of its own first token.
        other = torch.cat([ids[:, :PREFIX], ids.roll(1, 0)[:, PREFIX:]], 1)
        a, b = (model.lm_head(run(model, x, phi.expand(4, 4))[:, PREFIX - 1]) for x in (ids, other))
        result["max_first_token_change_when_suffix_changes"] = (a - b).abs().max().item()
    _, grad = gradient(model, ids.cpu(), zero.cpu(), "prefix")
    result["gradient"], result["finite_difference"], result["worst_gradient_error"] = grad.tolist(), {}, {}
    for size in (0.01, 0.003, 0.001):  # smaller steps trade curvature for rounding error
        numeric = torch.zeros(4, 4)
        with torch.no_grad():
            for k in range(4):
                step = torch.zeros(4, 4).cuda()
                step[:, k] = size
                numeric[:, k] = ((nll(model, ids, step, 1, PREFIX) - nll(model, ids, -step, 1, PREFIX))
                                 / (2 * size)).cpu()
        result["finite_difference"][str(size)] = numeric.tolist()
        result["worst_gradient_error"][str(size)] = (grad - numeric).abs().amax(0).tolist()
    torch.save(result, args.work / "check.pt")
    print(json.dumps(result, indent=1), flush=True)


def dev(args, store):
    ids = torch.load(args.work / "data.pt")["dev"]
    model, zero = load(args), torch.zeros(len(ids), 4)
    torch.set_float32_matmul_precision("high")
    _, prefix_grad = store("dev-grad-prefix", lambda: gradient(model, ids, zero, "prefix"))
    store("dev-grad-suffix", lambda: gradient(model, ids, zero, "suffix"))
    store("dev-original", lambda: suffix(model, ids, zero))
    for variant in VARIANTS:
        for step in STEPS:
            store(f"dev-{variant}-{step}",
                  lambda: suffix(model, ids, project(step * direction(prefix_grad, variant))))
    for k, (phi, _) in enumerate(fit(model, ids, "prefix", store, "dev-shared-fit", shared=True)):
        store(f"dev-shared-{k}", lambda: {"phi": phi[0], "suffix": suffix(model, ids, phi)})
    for k in range(4):  # one knob at a time, the same for every document
        for value in (-BOX, BOX) if k % 2 == 0 else (BOX,):
            phi = zero.clone()
            phi[:, k] = value
            store(f"dev-axis-{k}-{value}", lambda: suffix(model, ids, phi))
    # Many prefix steps instead of one: is the single step what limits the gain?
    store("dev-prefix-many", lambda: suffix(
        model, ids, best(fit(model, ids, "prefix", store, "dev-prefix-fit"))[0]))


def best(visited):
    """Per document, the visited phi with the lowest loss."""
    losses = torch.stack([loss for _, loss in visited])
    pick = losses.argmin(0)
    phi = torch.stack([phi for phi, _ in visited])[pick, torch.arange(len(pick))]
    return phi, losses.amin(0)


def oracle(args, store):
    ids = torch.load(args.work / "data.pt")["dev"]
    model = load(args)
    torch.set_float32_matmul_precision("high")
    store("oracle-0.05", lambda: best(fit(model, ids, "suffix", store, "oracle-fit-0.05")))
    store("oracle-0.2", lambda: best(fit(model, ids, "suffix", store, "oracle-fit-0.2", box=0.2)))


def chosen(work):
    """Everything the test stage takes from dev."""
    base = torch.load(work / "dev-original.pt").mean().item()
    steps = {}
    for variant in VARIANTS:
        losses = {0.0: base, **{s: torch.load(work / f"dev-{variant}-{s}.pt").mean().item() for s in STEPS}}
        steps[variant] = (min(losses, key=losses.get), losses)
    shared = [torch.load(file) for file in sorted(work.glob("dev-shared-[0-9].pt"))]
    pick = min(range(len(shared)), key=lambda k: shared[k]["suffix"].mean().item())
    return steps, shared[pick]["phi"], pick


def test(args, store):
    data = torch.load(args.work / "data.pt")
    ids, (steps, shared, _) = data["test"], chosen(args.work)
    model, zero = load(args), torch.zeros(len(ids), 4)
    torch.set_float32_matmul_precision("high")
    grads = torch.cat([store(f"test-grad-{i}", lambda: gradient(model, ids[i:i + 64], zero[:64], "prefix")[1])
                       for i in range(0, len(ids), 64)])
    own = {variant: project(steps[variant][0] * direction(grads, variant)) for variant in VARIANTS}
    if steps["joint"][0] == 0:  # dev prefers no update; the swap still needs a step to be about something
        own["joint"] = project(0.01 * direction(grads))
    swapped, far = own["joint"].clone(), own["joint"].clone()
    for target, pairs in ((swapped, data["pairs"]), (far, data["random_pairs"])):
        for i, j, *_ in pairs:
            target[i], target[j] = own["joint"][j], own["joint"][i]
    conditions = {"original": zero, "shared": shared.expand(len(ids), 4), **own, "swapped": swapped,
                  "swapped_random": far}
    torch.save(conditions, args.work / "test-phi.pt")
    for name, phi in conditions.items():
        for i in range(0, len(ids), 128):
            store(f"test-{name}-{i}", lambda: suffix(model, ids[i:i + 128], phi[i:i + 128]))


def cost(args, store):
    """bf16, one document at a time: time to the first token, then greedy decoding."""
    ids = torch.load(args.work / "data.pt")["dev"][:9, :PREFIX]
    model, step = load(args, torch.bfloat16), chosen(args.work)[0]["joint"][0] or 0.01
    rows = []
    for number, document in enumerate(ids):
        for adapt in (False, True):
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            started, x = time.time(), document[None].cuda()
            phi = project(step * direction(gradient(model, document[None], torch.zeros(1, 4), "prefix")[1])).cuda() \
                if adapt else None
            calibrated = torch.cuda.max_memory_allocated()
            with torch.no_grad():
                cache = KeyValues()
                token = model.lm_head(run(model, x, phi, cache)[:, -1:]).argmax(-1)
                token.item()
                first, marks = time.time() - started, {}
                for n in range(1, 512):
                    token = model.lm_head(run(model, token, phi, cache, PREFIX + n - 1)).argmax(-1)
                    if n + 1 in (128, 512):
                        token.item()
                        marks[n + 1] = time.time() - started
            if number:  # the first document only warms up
                rows.append({"adapt": adapt, "first_token": first, **{f"total_{n}": t for n, t in marks.items()},
                             "decode_tokens_per_second": 511 / (marks[512] - first),
                             "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                             "peak_gib_during_calibration": calibrated / 2**30})
        print(rows[-2:], flush=True)
    torch.save(rows, args.work / "cost.pt")


# ---------------------------------------------------------------- report

def interval(values, seed=0):
    """Mean and 95% bootstrap interval over the first dimension."""
    generator = torch.Generator().manual_seed(seed)
    values = values.double()
    means = torch.cat([values[torch.randint(len(values), (1000, len(values)), generator=generator)].mean(1)
                       for _ in range(10)])
    low, high = torch.quantile(means, torch.tensor([0.025, 0.975], dtype=torch.double)).tolist()
    return {"mean": values.mean().item(), "low": low, "high": high}


def report(args, store):
    work = args.work
    get = lambda name: torch.load(work / f"{name}.pt")
    data, out = get("data"), {}
    if (work / "check.pt").exists():
        out["check"] = get("check")
    base = get("dev-original")
    steps, shared, pick = chosen(work)
    (_, ga), (_, gb) = get("dev-grad-prefix"), get("dev-grad-suffix")
    unit = lambda g: g / g.norm(dim=1, keepdim=True)
    cross = unit(ga) @ unit(gb).T
    off = ~torch.eye(len(ga), dtype=torch.bool)
    pa, pb = direction(ga), direction(gb)
    out["dev"] = {
        "original": base.mean().item(),
        "steps": {v: {"chosen": s, "suffix_gain": {str(k): base.mean().item() - x for k, x in losses.items()}}
                  for v, (s, losses) in steps.items()},
        "shared": {"iterate": pick, "phi": shared.tolist(),
                   "gain": interval(base - get(f"dev-shared-{pick}")["suffix"]),
                   "visited": [{"phi": v["phi"].tolist(), "gain": (base - v["suffix"]).mean().item()}
                               for v in (get(f"dev-shared-{k}") for k in range(9))]},
        "axis_gain": {f.stem[9:]: interval(base - torch.load(f)) for f in sorted(work.glob("dev-axis-*.pt"))},
        "many_prefix_steps_gain": interval(base - get("dev-prefix-many")),
        "gradient": {
            "prefix_mean": ga.mean(0).tolist(), "prefix_sd": ga.std(0).tolist(),
            "suffix_mean": gb.mean(0).tolist(), "suffix_sd": gb.std(0).tolist(),
            "share_positive_prefix": (ga > 0).float().mean(0).tolist(),
            "cosine_prefix_suffix_same_document": cross.diag().mean().item(),
            "cosine_prefix_suffix_other_document": cross[off].mean().item(),
            "centred_correlation_per_knob": [torch.corrcoef(torch.stack([ga[:, k], gb[:, k]]))[0, 1].item()
                                             for k in range(4)],
            "cosine_between_documents": (unit(ga) @ unit(ga).T)[off].mean().item()}}
    first_order = {}
    for step in STEPS:
        predicted = -(gb * project(step * pa)).sum(1)
        actual = base - get(f"dev-joint-{step}")
        first_order[str(step)] = {"sign_agreement": (predicted.sign() == actual.sign()).float().mean().item(),
                                  "correlation": torch.corrcoef(torch.stack([predicted, actual]))[0, 1].item()}
    out["dev"]["first_order"] = first_order
    for box in ("0.05", "0.2"):
        if (work / f"oracle-{box}.pt").exists():
            phi, loss = get(f"oracle-{box}")
            start = get(f"oracle-fit-{box}-0")[0]
            out["dev"][f"oracle_{box}"] = {"gain": interval(start - loss), "phi_mean": phi.mean(0).tolist(),
                                           "phi_sd": phi.std(0).tolist()}
    if (work / "test-phi.pt").exists():
        phi = get("test-phi")
        loss = {name: torch.cat([get(f"test-{name}-{i}") for i in range(0, len(data["test"]), 128)]) for name in phi}
        i, j = torch.tensor([p[:2] for p in data["pairs"]]).T
        by_pair = lambda x: (x[i] + x[j]) / 2
        a, b = torch.tensor(data["random_pairs"]).T
        out["test"] = {
            "conditions": {name: {"nll": x.mean().item(), "win_rate": (x < loss["original"]).float().mean().item(),
                                  "gain": interval(by_pair(loss["original"] - x)),
                                  "phi_mean": phi[name].mean(0).tolist(), "phi_sd": phi[name].std(0).tolist()}
                           for name, x in loss.items()},
            "joint_over_shared": interval(by_pair(loss["shared"] - loss["joint"])),
            "matching_gain": interval(by_pair(loss["swapped"] - loss["joint"])),
            "matching_gain_random_pairs": interval(((loss["swapped_random"] - loss["joint"])[a]
                                                    + (loss["swapped_random"] - loss["joint"])[b]) / 2),
            "share_at_bound": (phi["joint"].abs() >= BOX - 1e-6).float().mean(0).tolist(),
            "per_document": {"loss": {k: [round(v, 6) for v in x.tolist()] for k, x in loss.items()},
                             "phi_joint": [[round(v, 5) for v in row] for row in phi["joint"].tolist()],
                             "pairs": data["pairs"]}}
    if (work / "cost.pt").exists():
        rows = get("cost")
        out["cost"] = {name: {key: sorted(r[key] for r in rows if r["adapt"] is flag)[len(rows) // 4]
                              for key in rows[0] if key != "adapt"}
                       for name, flag in (("original", False), ("joint", True))}
    out["articles"] = data["rows"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, ensure_ascii=False) + "\n")
    print(json.dumps({k: ({a: b for a, b in v.items() if a != "per_document"} if isinstance(v, dict) else len(v))
                      for k, v in out.items()}, indent=1, ensure_ascii=False))


def main():
    stages = {f.__name__: f for f in (check, dev, oracle, test, cost, report)}
    parser = argparse.ArgumentParser()
    parser.add_argument("stages", nargs="+", choices=["prepare", *stages])
    parser.add_argument("--model", required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--wiki", type=Path, help="prepare: parquet file of English Wikipedia")
    parser.add_argument("--output", type=Path, default=Path("results/ouro-tta/first-round.json"))
    parser.add_argument("--dev", type=int, default=64)
    parser.add_argument("--test", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    for stage in args.stages:
        if stage == "prepare":
            prepare(args)
        else:
            stages[stage](args, Store(args.work))
            print(f"stage {stage} finished", flush=True)


if __name__ == "__main__":
    main()
