#!/usr/bin/env python
"""Reinforcement learning of Ouro-1.4B-Thinking for accuracy within a stated budget.

Every token runs --depth loops (default 2). The prompt tells the model how many reasoning tokens it may write (--budgets). The
reasoning is cut there, then the model is asked for the boxed answer exactly as in the evaluation
(ouro_loop_distill.py sample). Reward: 1 if that answer is right, else 0.

GRPO without a KL term: per question --group traces at one budget, advantage = (reward - group mean) / group std,
one gradient step per batch (fully on-policy, so no ratio clipping is needed), loss averaged over all reasoning
tokens of the batch. All weights are trained except embeddings and output layer, as in ouro_loop_distill.py.
Runs on one or more GPUs with torchrun; each GPU samples its own questions and the gradients are summed.

--engine vllm samples with vLLM 0.26.0 instead of our own decoding (run with the envs/vllm026 Python, see
scripts/slurm/arrhenius_vllm.sbatch): every GPU gets its own vLLM engine in a child process that sees only that GPU,
and after every step the new weights reach it through CUDA IPC handles (no copy through the CPU).

  train  python -m torch.distributed.run --nproc-per-node 4 -m experiments.ouro_budget_rl train ...
Evaluation uses ouro_loop_distill.py sample --say-budget.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

TEMPERATURE = 0.7


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["train"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--work", type=Path, help="unused, for the shared sbatch script")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--part", type=int, nargs="+", default=[0, 0],
                        help="question ranges to use, pairs of first and last (0 for the end)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budgets", type=int, nargs="+", default=[512, 1024], help="reasoning tokens")
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--group", type=int, default=8, help="traces per question")
    parser.add_argument("--questions-per-gpu", type=int, default=8)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--batch-tokens", type=int, default=9000)
    parser.add_argument("--memory", type=float, default=40, help="GB for keys and values while sampling (hf engine)")
    parser.add_argument("--engine", choices=["hf", "vllm"], default="hf")
    parser.add_argument("--vllm-share", type=float, default=0.55, help="vllm engine: share of GPU memory it may use")
    parser.add_argument("--minutes", type=float, default=200, help="stop and save after this")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start", help="continue from this saved step folder (weights, and optimizer.pt if there)")
    parser.add_argument("--first-step", type=int, default=0, help="with --start: the step it was saved at, so that "
                        "the questions continue where they stopped")
    args = parser.parse_args()

    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from safetensors.torch import save_file
    from torch.utils.checkpoint import checkpoint

    from experiments.ouro_depth_length import ANSWER, closed, serve
    from experiments.ouro_depth_length_report import same
    from experiments.ouro_loop_distill import setup
    from experiments.ouro_tta import load

    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    if world > 1:
        dist.init_process_group("nccl")
    say = print if rank == 0 else (lambda *a, **k: None)
    began = time.time()
    deadline = began + 60 * args.minutes

    torch_, tokenizer, ends, prompt = setup(args)
    everything = json.loads(args.questions.read_text())
    pool = []
    for first, last in zip(args.part[::2], args.part[1::2]):
        pool += everything[first:last or None]
    per_step = args.questions_per_gpu * world
    say(f"{len(pool)} questions, {per_step} per step, {args.steps} steps, {world} GPUs", flush=True)
    if len(pool) < per_step * args.steps:
        say("warning: questions are reused", flush=True)
    rng = random.Random(args.seed)
    budget_of = [rng.choice(args.budgets) for _ in pool]
    if args.engine == "vllm":  # before the trainer takes memory: vLLM sizes its cache from the free memory
        llm, vllm_sample, vllm_push, vllm_check = start_vllm(args, pool, budget_of, prompt, ends, rank)

    weights_from = argparse.Namespace(model=args.start or args.model)
    policy = load(weights_from, torch.float32)
    policy.requires_grad_(True)
    policy.lm_head.requires_grad_(False)
    policy.model.embed_tokens.requires_grad_(False)
    weights = [p for n, p in policy.named_parameters() if p.requires_grad and "early_exit_gate" not in n]
    if args.start and (Path(args.start) / "fp32.safetensors").exists():  # exact weights, not the bf16 copy
        from safetensors.torch import load_file
        policy.load_state_dict(load_file(Path(args.start) / "fp32.safetensors", device="cuda"))
        say("fp32 weights loaded", flush=True)
    if args.engine == "hf":
        sampler = load(weights_from, torch.bfloat16)  # bf16 copy for decoding, refreshed after every step
        copies = dict(sampler.named_parameters())
        pairs = [(p, copies[n]) for n, p in policy.named_parameters()]
        assert all(a.shape == b.shape for a, b in pairs) and len(pairs) == len(copies)
    elif args.start:
        vllm_push(policy)
    else:
        vllm_check(policy)
    optimizer = torch.optim.AdamW(weights, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95), fused=True)
    if args.start and (Path(args.start) / "optimizer.pt").exists():
        optimizer.load_state_dict(torch.load(Path(args.start) / "optimizer.pt", map_location="cuda"))
        say("optimizer state loaded", flush=True)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / 10))
    torch.manual_seed(args.seed * 1000 + rank)
    stopped = lambda tokens: tokens[-1] in ends
    answered = lambda tokens: stopped(tokens) or closed(tokenizer.decode(tokens)) is not None
    suffix = tokenizer(ANSWER, add_special_tokens=False).input_ids
    far = float("inf")

    def reasoning_logprobs(batch):
        """Sum over each trace of log p(token) at the sampling temperature, after args.depth loops."""
        width = max(len(p) + len(t) for p, t in batch)
        ids = torch.zeros(len(batch), width, dtype=torch.long)
        keep = torch.zeros(len(batch), width, dtype=torch.bool)
        for i, (p, t) in enumerate(batch):
            ids[i, :len(p) + len(t)] = torch.tensor(p + t)
            keep[i, len(p) - 1:len(p) + len(t) - 1] = True
        ids, keep = ids.cuda(), keep.cuda()
        place = torch.arange(width, device="cuda")[None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            state = policy.model.embed_tokens(ids)
            rotary = policy.model.rotary_emb(state, place)
            for loop in range(args.depth):
                for layer in policy.model.layers:
                    def run(x, layer=layer, loop=loop):
                        return layer(x, attention_mask=None, position_ids=place, past_key_value=None, use_cache=False,
                                     cache_position=None, position_embeddings=rotary, current_ut=loop)
                    state = checkpoint(run, state, use_reentrant=False)
                state = policy.model.norm(state)
            logits = policy.lm_head(state[keep])
        each = -F.cross_entropy(logits.float() / TEMPERATURE, ids.roll(-1, 1)[keep], reduction="none")
        return torch.zeros(len(batch), device="cuda").index_add(0, keep.nonzero()[:, 0], each)

    def save(step, last=False):
        """Weights in bf16 for evaluation; at the last step also the fp32 weights' optimizer state, to continue."""
        if rank:
            return
        folder = args.out / f"step-{step}"
        folder.mkdir(parents=True, exist_ok=True)
        for file in Path(args.model).iterdir():
            if file.suffix in (".json", ".py", ".txt"):
                shutil.copy(file, folder / file.name)
        save_file({k: v.to(torch.bfloat16).contiguous().cpu() for k, v in policy.state_dict().items()},
                  folder / "model.safetensors", metadata={"format": "pt"})
        if last:
            torch.save(optimizer.state_dict(), folder / "optimizer.pt")
            save_file({k: v.contiguous().cpu() for k, v in policy.state_dict().items()}, folder / "fp32.safetensors",
                      metadata={"format": "pt"})
        print("saved", folder, flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    log = (args.out / "log.jsonl").open("a") if rank == 0 else None
    for step in range(args.first_step + 1, args.steps + 1):
        tick = time.time()
        start = ((step - 1) * per_step + rank * args.questions_per_gpu) % len(pool)
        mine = [(start + i) % len(pool) for i in range(args.questions_per_gpu)]
        requests = []
        for index in mine:
            q, limit = pool[index], budget_of[index]
            ids = prompt(q["question"], limit)
            for k in range(args.group):
                requests.append({"key": (index, k), "ids": ids, "limit": limit, "prompt": ids})
        if args.engine == "vllm":
            traces, reward = vllm_sample(mine, suffix, lambda text, index: float(same(closed(text), pool[index]["target"])))
        else:
            traces = {}
            longest = max(len(r["ids"]) for r in requests) + max(args.budgets) + 1
            for r, tokens, _ in serve(sampler, requests, args.depth, longest, TEMPERATURE, stopped, far,
                                      args.memory * 1e9):
                traces[r["key"]] = (r["prompt"], tokens)
            asks = []
            for key, (ids, tokens) in traces.items():
                body = tokens[:-1] if stopped(tokens) else tokens
                asks.append({"key": key, "ids": ids + body + suffix, "limit": 64})
            asks.sort(key=lambda r: -len(r["ids"]))
            reward = {key: 0.0 for key in traces}
            for r, tokens, finished in serve(sampler, asks, args.depth, len(asks[0]["ids"]) + 65, 0.0, answered, far,
                                             args.memory * 1e9):
                if finished:
                    reward[r["key"]] = float(same(closed(tokenizer.decode(tokens)), pool[r["key"][0]]["target"]))
        sampled = time.time() - tick
        # Group-relative advantages; groups where every trace scores the same give no signal.
        batch, stats = [], torch.zeros(10, device="cuda")
        for index in mine:
            scores = torch.tensor([reward[(index, k)] for k in range(args.group)])
            spread = scores.std().item()
            tight = budget_of[index] == min(args.budgets)
            lengths = [len(traces[(index, k)][1]) for k in range(args.group)]
            done = [stopped(traces[(index, k)][1]) for k in range(args.group)]
            stats += torch.tensor([scores.mean().item() * tight, scores.mean().item() * (not tight), tight, not tight,
                                   sum(lengths) / len(lengths) * tight, sum(lengths) / len(lengths) * (not tight),
                                   sum(done) / len(done) * tight, sum(done) / len(done) * (not tight),
                                   spread == 0, 1], device="cuda")
            if spread == 0:
                continue
            for k in range(args.group):
                advantage = (reward[(index, k)] - scores.mean().item()) / (spread + 1e-6)
                batch.append((*traces[(index, k)], advantage))
        count = torch.tensor([float(sum(len(t) for _, t, _ in batch))], device="cuda")
        if world > 1:
            dist.all_reduce(count)
            dist.all_reduce(stats)
        batch.sort(key=lambda e: len(e[0]) + len(e[1]))
        pack, packs = [], []
        for e in batch:
            if pack and (len(pack) + 1) * (len(e[0]) + len(e[1])) > args.batch_tokens:
                packs.append(pack)
                pack = []
            pack.append(e)
        if pack:
            packs.append(pack)
        for pack in packs:
            advantage = torch.tensor([a for _, _, a in pack], device="cuda")
            loss = -(advantage * reasoning_logprobs([(p, t) for p, t, _ in pack])).sum() / count.clamp(min=1)
            loss.backward()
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
            bad = [n for n, p in policy.named_parameters() if not torch.isfinite(p).all()]
            if bad:
                raise FloatingPointError(f"step {step}: weights not finite: {bad[:5]}")
            if args.engine == "hf":
                for p32, p16 in pairs:
                    p16.copy_(p32)
                bad = [n for n, p in sampler.named_parameters() if not torch.isfinite(p).all()]
                if bad:
                    raise FloatingPointError(f"step {step}: bf16 copy not finite: {bad[:5]}")
        if args.engine == "vllm":
            vllm_push(policy)
        s = stats.tolist()
        row = {"step": step, "reward": [s[0] / max(s[2], 1), s[1] / max(s[3], 1)],
               "tokens": [s[4] / max(s[2], 1), s[5] / max(s[3], 1)],
               "finished": [s[6] / max(s[2], 1), s[7] / max(s[3], 1)], "flat groups": s[8] / s[9],
               "grad": norm.item(), "sample s": round(sampled), "step s": round(time.time() - tick),
               "GB": round(torch.cuda.max_memory_allocated() / 1e9)}
        say(json.dumps(row), flush=True)
        if log:
            print(json.dumps(row), file=log, flush=True)
        out_of_time = time.time() + 1.2 * (time.time() - tick) > deadline
        if step % args.save_every == 0 or step == args.steps or out_of_time:
            save(step, last=step == args.steps or out_of_time)
        if out_of_time:
            say("stopping: time", flush=True)
            break
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def receive_weights(worker, names, handles):
    """Runs inside the vLLM engine process: rebuild the trainer's tensors from their CUDA IPC handles (keyed by
    the physical GPU, which has another index there) and load them into the model."""
    import base64
    import pickle

    import torch
    from torch.multiprocessing.reductions import rebuild_cuda_tensor

    device = worker.device.index
    uuid = str(torch.cuda.get_device_properties(device).uuid)
    weights = []
    for name, handle in zip(names, pickle.loads(base64.b64decode(handles))):
        parts = list(handle[uuid])
        parts[6] = device  # index 6 of reduce_tensor's arguments is the device index
        weights.append((name, rebuild_cuda_tensor(*parts)))
    loaded = worker.get_model().load_weights(weights)
    torch.cuda.synchronize()
    return len(loaded)


def start_vllm(args, pool, budget_of, prompt, ends, rank):
    """One vLLM engine for this GPU. Returns it, sample(question indices, answer suffix, score) -> (traces, reward)
    in the same form as the hf engine, and push(policy) that loads the policy's weights into it."""
    import base64
    import pickle

    import torch
    from torch.multiprocessing.reductions import reduce_tensor
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"  # our own pickled IPC handles, between our own processes
    prompts = [prompt(q["question"], b) for q, b in zip(pool, budget_of)]
    # The engine runs in a child process: let it see only this GPU, and not the torchrun variables, so that it sets
    # up its own one-process group instead of joining ours.
    saved = {k: os.environ.pop(k) for k in list(os.environ)
             if k in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "GROUP_RANK", "ROLE_RANK", "ROLE_NAME",
                      "GROUP_WORLD_SIZE", "ROLE_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "CUDA_VISIBLE_DEVICES")
             or k.startswith("TORCHELASTIC_")}  # TORCHELASTIC_USE_AGENT_STORE would make it wait for torchrun's store
    visible = saved.get("CUDA_VISIBLE_DEVICES")
    local = int(saved.get("LOCAL_RANK", 0))
    os.environ["CUDA_VISIBLE_DEVICES"] = visible.split(",")[local] if visible else str(local)
    try:
        llm = LLM(model=args.model, dtype="bfloat16", trust_remote_code=True, seed=args.seed * 1000 + rank,
                  hf_overrides={"total_ut_steps": args.depth},
                  max_model_len=max(map(len, prompts)) + max(args.budgets) + 64 + 8,
                  gpu_memory_utilization=args.vllm_share, enable_prefix_caching=True)
    finally:
        del os.environ["CUDA_VISIBLE_DEVICES"]
        os.environ.update(saved)
    stop = sorted(ends)

    def sample(mine, suffix, score):
        inputs = [TokensPrompt(prompt_token_ids=prompts[i]) for i in mine]
        params = [SamplingParams(n=args.group, temperature=TEMPERATURE, max_tokens=budget_of[i], stop_token_ids=stop,
                                 skip_special_tokens=False) for i in mine]
        traces = {}
        for index, result in zip(mine, llm.generate(inputs, params, use_tqdm=False)):
            for k, out in enumerate(result.outputs):
                traces[(index, k)] = (prompts[index], list(out.token_ids))
        keys = list(traces)
        asks = []
        for key in keys:
            ids, tokens = traces[key]
            body = tokens[:-1] if tokens and tokens[-1] in ends else tokens
            asks.append(TokensPrompt(prompt_token_ids=ids + body + suffix))
        answer = SamplingParams(temperature=0.0, max_tokens=64, stop_token_ids=stop, skip_special_tokens=False)
        tokenizer = llm.get_tokenizer()
        reward = {}
        for key, result in zip(keys, llm.generate(asks, answer, use_tqdm=False)):
            reward[key] = score(tokenizer.decode(list(result.outputs[0].token_ids)), key[0])
        return traces, reward

    def push(policy):
        names, tensors = [], []
        for name, p in policy.named_parameters():
            names.append(name)
            tensors.append(p.detach().to(torch.bfloat16).contiguous())
        uuid = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
        handles = [{uuid: reduce_tensor(t)[1]} for t in tensors]
        torch.cuda.synchronize()
        loaded = llm.collective_rpc(receive_weights, args=(names, base64.b64encode(pickle.dumps(handles)).decode()))
        llm.reset_prefix_cache()
        if not pushes:
            pushes.append(loaded)
            print(f"rank {rank}: sent {len(names)} tensors, engine loaded {loaded}", flush=True)

    pushes = []

    def check(policy):
        """Greedy decoding of one prompt before and after loading the policy's weights; with unchanged weights the
        two must agree."""
        ask = [TokensPrompt(prompt_token_ids=prompts[0])]
        greedy = SamplingParams(temperature=0.0, max_tokens=48)
        before = list(llm.generate(ask, greedy, use_tqdm=False)[0].outputs[0].token_ids)
        push(policy)
        after = list(llm.generate(ask, greedy, use_tqdm=False)[0].outputs[0].token_ids)
        print(f"rank {rank}: greedy tokens equal after loading weights: {before == after}", flush=True)

    return llm, sample, push, check


if __name__ == "__main__":
    main()
