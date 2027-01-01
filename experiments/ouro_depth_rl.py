#!/usr/bin/env python
"""Budget RL of Ouro-1.4B-Thinking with per-token depth: the model learns both what to write and, through its own
exit gate, how many loops each token runs, within a budget counted in loops (sum over reasoning tokens).

Modes (--mode):
  softgate  every token runs at least 2 and at most 4 loops. After loop k = 2, 3 it runs one more loop with probability
            sigmoid((logit(q) - logit(cdf_k)) / tau), cdf_k = 1 - prod_{j<=k} (1 - sigmoid(gate(h_j))) the cumulative
            exit probability of Ouro's exit gate, q = --quantile. Greedy (probability above 1/2) this is exactly the
            "gate" rule of ouro_depth_controller.py (one more loop while cdf_k < q), so at step 0 the greedy policy is
            the 64.1% row of experiment 9. The whole model and the gate are trained.
  2         every token runs 2 loops: the same budget RL, learning only length (the baseline).
  gate      ablation: depth from the original deterministic gate rule (one more loop while cdf_k < q), the gate frozen;
            depth decisions carry no log-probability, only the trunk is trained.
  rand      ablation: depth at random, independent of the gate: a third loop with probability --share, then a fourth
            with probability --share4 (defaults match the softgate run's average depth); gate frozen, trunk trained.

Budget B (--budget, loops): when the next token can no longer get 2 loops (3 for a third, 4 for a fourth) it is cut;
the model then writes the boxed answer (--answer-depth loops, greedy, not counted), as in the evaluation. Reward 1
if that answer is right. The prompt states B / 2 reasoning tokens, as in experiments 6 and 8.

Exact keys and values: decoding runs all 4 loops for every token (ouro_depth_controller.generate), so later tokens see
the exact deeper keys and values. The training forward does the same over the whole sequence at once (4 loops, causal
attention), takes for every position the output of the loop it chose for the token's log-probability, and the gate
outputs for the log-probability of its depth decisions. Forced decisions (budget, or no third loop) carry none.

GRPO without a KL term, as ouro_budget_rl.py: --group traces per question, advantage = (reward - mean) / std, flat
groups skipped, one on-policy step per batch, loss = -sum(advantage * (log p(tokens) + log p(decisions))) / number of
reasoning tokens. All weights except embeddings and output layer are trained; the gate with its own --gate-lr.

  check  (1 GPU) recomputed log-probabilities of tokens and decisions must match the ones at sampling, and the greedy
         soft gate must decode like the gate rule
  train  torchrun --nproc-per-node N -m experiments.ouro_depth_rl train --questions mixed.json ...
Evaluate saved steps with ouro_depth_controller.py eval --model STEP_DIR --group gate|2.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import shutil
import time
from pathlib import Path

TEMPERATURE = 0.7


def logit(c):
    import torch
    c = c.clamp(1e-6, 1 - 1e-6)
    return torch.log(c) - torch.log1p(-c)


def recompute(policy, batch, loops, quantile, tau, decisions):
    """For each (prompt, trace) of the batch: summed log-probability of the reasoning tokens (each at the loop the
    token chose) and of the free depth decisions; also the per-token values, for checks."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    width = max(len(p) + len(t["tokens"]) for p, t in batch)
    ids = torch.zeros(len(batch), width, dtype=torch.long)
    keep = torch.zeros(len(batch), width, dtype=torch.bool)
    for i, (p, t) in enumerate(batch):
        ids[i, :len(p) + len(t["tokens"])] = torch.tensor(p + t["tokens"])
        keep[i, len(p) - 1:len(p) + len(t["tokens"]) - 1] = True
    ids, keep = ids.cuda(), keep.cuda()
    row = keep.nonzero()[:, 0]
    depth = torch.tensor([d for _, t in batch for d in t["depths"]], device="cuda")
    target = ids.roll(-1, 1)[keep]
    place = torch.arange(width, device="cuda")[None]
    states = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        state = policy.model.embed_tokens(ids)
        rotary = policy.model.rotary_emb(state, place)
        for loop in range(loops):
            for layer in policy.model.layers:
                def run(x, layer=layer, loop=loop):
                    return layer(x, attention_mask=None, position_ids=place, past_key_value=None, use_cache=False,
                                 cache_position=None, position_embeddings=rotary, current_ut=loop)
                state = checkpoint(run, state, use_reentrant=False)
            state = policy.model.norm(state)
            states.append(state[keep])
        stacked = torch.stack(states)  # (loops, positions, width)
        chosen = stacked[(depth - 1).clamp(max=loops - 1), torch.arange(len(depth), device="cuda")]
        logits = policy.lm_head(chosen)
    token = -F.cross_entropy(logits.float() / TEMPERATURE, target, reduction="none")
    tokens = torch.zeros(len(batch), device="cuda").index_add(0, row, token)
    decision = torch.zeros(len(token), 2, device="cuda")
    if decisions:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            gate = [policy.model.early_exit_gate(h).float()[:, 0] for h in states[:3]]
        stay, cdf = torch.ones_like(token), []
        for g in gate:
            stay = stay * (1 - torch.sigmoid(g))
            cdf.append(1 - stay)
        z = (logit(torch.tensor(quantile, device="cuda")) - torch.stack([logit(cdf[1]), logit(cdf[2])], 1)) / tau
        go = torch.tensor([g for _, t in batch for g in t["go"]], device="cuda", dtype=torch.bool)
        free = torch.tensor([f for _, t in batch for f in t["free"]], device="cuda", dtype=torch.bool)
        decision = torch.where(go, F.logsigmoid(z), F.logsigmoid(-z)) * free
    decisions_sum = torch.zeros(len(batch), device="cuda").index_add(0, row, decision.sum(1))
    return tokens, decisions_sum, token, decision, (torch.sigmoid(z) if decisions else None)


def load_policy(args):
    import torch

    from experiments.ouro_tta import load

    policy = load(argparse.Namespace(model=args.start or args.model), torch.float32)
    policy.requires_grad_(True)
    policy.lm_head.requires_grad_(False)
    policy.model.embed_tokens.requires_grad_(False)
    if args.start and (Path(args.start) / "fp32.safetensors").exists():
        from safetensors.torch import load_file
        policy.load_state_dict(load_file(Path(args.start) / "fp32.safetensors", device="cuda"))
    gate = [p for n, p in policy.named_parameters() if "early_exit_gate" in n]
    trunk = [p for n, p in policy.named_parameters() if p.requires_grad and "early_exit_gate" not in n]
    if args.mode != "softgate":
        for p in gate:
            p.requires_grad_(False)
        gate = []
    return policy, trunk, gate


def sampling_setup(args):
    """bf16 sampler (with the prompt and answer helpers of ouro_depth_controller) and the decoding mode."""
    from experiments.ouro_depth_controller import setup_model

    model_args = argparse.Namespace(model=args.start or args.model, plain_prompt=args.plain_prompt)
    sampler, prompt, suffix = setup_model(model_args)
    return sampler, prompt, suffix


def check(args):
    import torch

    from experiments.ouro_depth_controller import Noise, generate

    args.start = None
    policy, _, _ = load_policy(args)
    sampler, prompt, suffix = sampling_setup(args)
    questions = json.loads(args.questions.read_text())[:args.check_questions]
    prompts = [prompt(q["question"], args.budget) for q in questions for _ in range(2)]
    keys = list(range(len(prompts)))
    noise = Noise(sampler.lm_head.out_features, 5)
    run = lambda mode: generate(sampler, prompts, [args.budget] * len(prompts), keys, noise, mode,
                                memory=args.memory * 1e9, quantile=args.quantile, tau=args.tau)
    good = True
    # 1. greedy soft gate = gate rule (decoding on the GPU is not bitwise repeatable: compare with a repeat of the rule)
    gate1, gate2, soft = run("gate"), run("gate"), run("softgate-greedy")
    common = lambda a, c: next((i for i, (x, y) in enumerate(zip(a, c)) if x != y), min(len(a), len(c)))
    twice = sum(common(a["tokens"], c["tokens"]) for a, c in zip(gate1, gate2))
    same_ = sum(common(a["tokens"], c["tokens"]) for a, c in zip(gate1, soft))
    total = sum(len(t["tokens"]) for t in gate1)
    print(f"tokens before the first difference: gate twice {twice}, gate vs greedy soft gate {same_} (of {total})",
          flush=True)
    good &= same_ >= 0.5 * twice
    # 2. sampled soft gate: recomputed log-probabilities against the ones at sampling
    for mode in (["softgate", "2"] if args.mode == "softgate" else ["2"]):
        tick = time.time()
        traces = run(mode)
        took = time.time() - tick
        loops = 4 if mode == "softgate" else 2
        with torch.no_grad():
            tok_sum, dec_sum, tok, dec, p = recompute(policy, list(zip(prompts, traces)), loops, args.quantile,
                                                     args.tau, mode == "softgate")
        sampled = torch.tensor([v for t in traces for v in t["logp"]], device="cuda")
        diff = (tok - sampled).abs()
        depths = [d for t in traces for d in t["depths"]]
        line = (f"{mode}: {len(depths)} tokens in {took:.0f} s, deeper share "
                f"{sum(d > 2 for d in depths) / len(depths):.3f}, loops used {[sum(t['depths']) for t in traces][:6]}; "
                f"token log p recomputed - sampled: mean |d| {diff.mean():.4f}, 99% {diff.quantile(0.99):.4f}, "
                f"max {diff.max():.3f}; mean log p {tok.mean():.3f} vs {sampled.mean():.3f}")
        good &= float(diff.mean()) < 0.05 and abs(float(tok.mean() - sampled.mean())) < 0.02
        if mode == "softgate":
            p_sampled = torch.tensor([v for t in traces for v in t["p"]], device="cuda")
            free = torch.tensor([f for t in traces for f in t["free"]], device="cuda", dtype=torch.bool)
            go = torch.tensor([g for t in traces for g in t["go"]], device="cuda", dtype=torch.bool)
            pd = (p - p_sampled).abs()[free]
            extra = sum(d - 2 for d in depths)
            line += (f"; decisions: {int(free.sum())} free, p recomputed - sampled mean |d| {pd.mean():.4f}, "
                     f"max {pd.max():.3f}; 0.05 < p < 0.95: {float(((p_sampled > .05) & (p_sampled < .95))[free].float().mean()):.3f}; "
                     f"yes {int((go & free).sum())} = extra loops {extra}")
            good &= int((go & free).sum()) == extra and float(pd.mean()) < 0.02
            good &= all(sum(t["depths"]) <= args.budget for t in traces)
        print(line, flush=True)
    print("check passed" if good else "check FAILED", flush=True)
    raise SystemExit(not good)


def train(args):
    import torch
    import torch.distributed as dist
    from safetensors.torch import save_file

    from experiments.ouro_depth_controller import Noise, answers, generate
    from experiments.ouro_depth_length_report import same

    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    if world > 1:
        # long budgets: ranks can finish sampling far apart (16k: > 10 min, the default timeout)
        dist.init_process_group("nccl", timeout=datetime.timedelta(hours=3))
    say = print if rank == 0 else (lambda *a, **k: None)
    deadline = time.time() + 60 * args.minutes
    pool = json.loads(args.questions.read_text())
    per_step = args.questions_per_gpu * world
    say(f"{len(pool)} questions, {per_step} per step, {args.steps} steps, {world} GPUs, mode {args.mode}", flush=True)
    policy, trunk, gate = load_policy(args)
    sampler, prompt, suffix = sampling_setup(args)
    copies = dict(sampler.named_parameters())
    pairs = [(p, copies[n]) for n, p in policy.named_parameters()]
    assert len(pairs) == len(copies) and all(a.shape == b.shape for a, b in pairs)
    with torch.no_grad():  # the sampler must start from exactly the policy's weights
        for p32, p16 in pairs:
            p16.copy_(p32)
    groups = [{"params": trunk, "lr": args.lr}] + ([{"params": gate, "lr": args.gate_lr}] if gate else [])
    optimizer = torch.optim.AdamW(groups, weight_decay=0.0, betas=(0.9, 0.95))
    if args.start and (Path(args.start) / "optimizer.pt").exists():
        optimizer.load_state_dict(torch.load(Path(args.start) / "optimizer.pt", map_location="cuda"))
        say("optimizer state loaded", flush=True)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + args.first_step + 1) / 10))
    weights = trunk + gate
    noise = Noise(sampler.lm_head.out_features, args.seed * 7_777_777)
    torch.manual_seed(args.seed * 1000 + rank)
    loops = 2 if args.mode == "2" else 4

    def save(step, last=False):
        """bf16 weights for evaluation; fp32 weights and the optimizer too (only the newest step keeps them), so that
        a crashed or timed-out job can continue from the last save. Files are written under a temporary name first."""
        if rank:
            return
        folder = args.out / f"step-{step}"
        folder.mkdir(parents=True, exist_ok=True)
        for file in Path(args.model).iterdir():
            if file.suffix in (".json", ".py", ".txt"):
                shutil.copy(file, folder / file.name)

        def put(write, name):
            write(folder / (name + ".tmp"))
            os.replace(folder / (name + ".tmp"), folder / name)

        put(lambda f: save_file({k: v.to(torch.bfloat16).contiguous().cpu() for k, v in policy.state_dict().items()},
                                f, metadata={"format": "pt"}), "model.safetensors")
        put(lambda f: save_file({k: v.contiguous().cpu() for k, v in policy.state_dict().items()}, f,
                                metadata={"format": "pt"}), "fp32.safetensors")
        put(lambda f: torch.save(optimizer.state_dict(), f), "optimizer.pt")
        for older in args.out.glob("step-*"):
            if older != folder and int(older.name.split("-")[1]) < step:
                for name in ("fp32.safetensors", "optimizer.pt"):
                    (older / name).unlink(missing_ok=True)
        print("saved", folder, flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    log = (args.out / "log.jsonl").open("a") if rank == 0 else None
    for step in range(args.first_step + 1, args.steps + 1):
        tick = time.time()
        start = ((step - 1) * per_step + rank * args.questions_per_gpu) % len(pool)
        mine = [pool[(start + i) % len(pool)] for i in range(args.questions_per_gpu)]
        prompts, keys, budgets = [], [], []
        for j, q in enumerate(mine):
            qid = (step * world + rank) * args.questions_per_gpu + j
            # R-11 mixed budgets: each question (its whole group) gets one budget, cycling through --train-budgets
            b = args.train_budgets[qid % len(args.train_budgets)] if args.train_budgets else args.budget
            for k in range(args.group):
                prompts.append(prompt(q["question"], args.prompt_budget or b))
                keys.append(qid * args.group + k)
                budgets.append(b)
        traces = [None] * len(prompts)
        for b in sorted(set(budgets)):  # one decode per budget, so the KV pool is sized for that budget only
            idx = [i for i, x in enumerate(budgets) if x == b]
            for i, t in zip(idx, generate(sampler, [prompts[i] for i in idx], [b] * len(idx), [keys[i] for i in idx],
                                          noise, args.mode, memory=args.memory * 1e9, quantile=args.quantile,
                                          tau=args.tau, share=args.share, share4=args.share4)):
                traces[i] = t
        sampled = time.time() - tick
        found = answers(sampler, prompts, traces, suffix, depth=args.answer_depth)
        reward = [float(same(a, mine[i // args.group]["target"])) for i, a in enumerate(found)]
        if args.length_penalty:  # E6 baseline: correct traces lose up to alpha for length (tokens / budget-in-tokens)
            cap = args.budget / loops
            reward = [r * (1 - args.length_penalty * min(len(t["tokens"]) / cap, 1)) for r, t in zip(reward, traces)]
        per_budget = torch.zeros(len(args.train_budgets or [0]), 3, device="cuda")  # reward, tokens, traces
        for r, t, b in zip(reward, traces, budgets):
            row_b = args.train_budgets.index(b) if args.train_budgets else 0
            per_budget[row_b] += torch.tensor([r, len(t["tokens"]), 1.0], device="cuda")
        batch, stats = [], torch.zeros(10, device="cuda")
        for j in range(len(mine)):
            group = range(j * args.group, (j + 1) * args.group)
            scores = torch.tensor([reward[i] for i in group])
            spread = scores.std().item()
            stats[0] += scores.mean().item()
            stats[1] += spread == 0
            stats[9] += 1
            if spread == 0:
                continue
            for i in group:
                batch.append((prompts[i], traces[i], (reward[i] - scores.mean().item()) / (spread + 1e-6)))
        for t in traces:
            stats[2] += len(t["tokens"])
            stats[3] += sum(t["depths"])
            stats[4] += sum(d > 2 for d in t["depths"])
            stats[5] += t["natural"]
            stats[6] += 1
            stats[7] += sum(sum(f) for f in t["free"]) * (args.mode == "softgate")
            stats[8] += sum(p for ps, fs in zip(t["p"], t["free"]) for p, f in zip(ps, fs) if f)
        count = torch.tensor([float(sum(len(t["tokens"]) for _, t, _ in batch))], device="cuda")
        if world > 1:
            dist.all_reduce(count)
            dist.all_reduce(stats)
            dist.all_reduce(per_budget)
        batch.sort(key=lambda e: len(e[0]) + len(e[1]["tokens"]))
        packs, pack = [], []
        for e in batch:
            if pack and (len(pack) + 1) * (len(e[0]) + len(e[1]["tokens"])) > args.batch_tokens:
                packs.append(pack)
                pack = []
            pack.append(e)
        if pack:
            packs.append(pack)
        decision_logp = 0.0
        for pack in packs:
            advantage = torch.tensor([a for _, _, a in pack], device="cuda")
            tokens, decisions, *_ = recompute(policy, [(p, t) for p, t, _ in pack], loops, args.quantile, args.tau,
                                              args.mode == "softgate")
            loss = -(advantage * (tokens + decisions)).sum() / count.clamp(min=1)
            loss.backward()
            decision_logp += float(decisions.sum())
        if world > 1:
            for p in weights:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad)
        norm = torch.nn.utils.clip_grad_norm_(weights, 1.0)
        if not torch.isfinite(norm):
            raise FloatingPointError(f"gradient at step {step}")
        optimizer.step()
        schedule.step()
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            for p32, p16 in pairs:
                p16.copy_(p32)
            bad = [n for n, p in sampler.named_parameters() if not torch.isfinite(p).all()]
            if bad:
                raise FloatingPointError(f"step {step}: weights not finite: {bad[:5]}")
        s = stats.tolist()
        g = policy.model.early_exit_gate
        row = {"step": step, "reward": s[0] / s[9], "flat groups": s[1] / s[9], "tokens": s[2] / s[6],
               "loops": s[3] / s[6], "deeper share": s[4] / max(s[2], 1), "ended": s[5] / s[6],
               "free decisions per token": s[7] / max(s[2], 1), "mean p(one more loop)": s[8] / max(s[7], 1),
               "gate bias": float(g.bias), "gate weight norm": float(g.weight.norm()), "grad": norm.item(),
               "sample s": round(sampled), "step s": round(time.time() - tick),
               "GB": round(torch.cuda.max_memory_allocated() / 1e9)}
        if args.train_budgets:
            pb = per_budget.tolist()
            row["by budget"] = {str(b): {"reward": round(x[0] / max(x[2], 1), 4), "tokens": round(x[1] / max(x[2], 1))}
                                for b, x in zip(args.train_budgets, pb)}
        say(json.dumps(row), flush=True)
        if log:
            print(json.dumps(row), file=log, flush=True)
        out_of_time = time.time() + 1.3 * (time.time() - tick) > deadline
        if step % args.save_every == 0 or step == args.steps or out_of_time:
            save(step, last=step == args.steps or out_of_time)
        if out_of_time:
            say("stopping: time", flush=True)
            break
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["check", "train"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--work", type=Path, help="unused, for the shared sbatch script")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--mode", choices=["softgate", "2", "gate", "rand"], default="softgate")
    parser.add_argument("--budget", type=int, default=4096, help="loops")
    parser.add_argument("--train-budgets", type=int, nargs="+",
                        help="R-11 mixed-budget training: budgets (loops) cycled over questions; overrides --budget")
    parser.add_argument("--quantile", type=float, default=0.2857, help="gate threshold q (greedy = the gate rule)")
    parser.add_argument("--tau", type=float, default=1.0, help="softness of the depth decisions, in logit units")
    parser.add_argument("--share", type=float, default=0.41, help="mode rand: probability of a third loop")
    parser.add_argument("--share4", type=float, default=0.055, help="mode rand: probability of a fourth after a third")
    parser.add_argument("--answer-depth", type=int, default=4)
    parser.add_argument("--plain-prompt", action="store_true", help="do not state the budget in the prompt")
    parser.add_argument("--prompt-budget", type=int, help="budget (loops) stated in the prompt; default --budget. "
                        "Lets fixed-2 training cut at the loops the gate spends at test time while the prompt matches the test")
    parser.add_argument("--group", type=int, default=8)
    parser.add_argument("--questions-per-gpu", type=int, default=8)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--first-step", type=int, default=0)
    parser.add_argument("--start", help="continue from this saved step folder")
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--gate-lr", type=float, default=1e-4)
    parser.add_argument("--batch-tokens", type=int, default=40000, help="tokens per training forward")
    parser.add_argument("--memory", type=float, default=150, help="GB for keys and values while decoding")
    parser.add_argument("--minutes", type=float, default=600)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--length-penalty", type=float, default=0.0,
                        help="alpha: a correct trace earns 1 - alpha * tokens / (budget / loops); wrong ones earn 0")
    parser.add_argument("--check-questions", type=int, default=8)
    args = parser.parse_args()
    if args.train_budgets and (args.length_penalty or args.prompt_budget):
        parser.error("--train-budgets cannot be combined with --length-penalty or --prompt-budget")
    {"check": check, "train": train}[args.stage](args)


if __name__ == "__main__":
    main()
