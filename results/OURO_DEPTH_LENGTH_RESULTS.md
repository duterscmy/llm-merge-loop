# Loop more or write more? Ouro-1.4B-Thinking at fixed budgets

Pre-experiment for the "Think Deeper or Think Longer" proposal (2026-12-16, no training).

## Setup

- 64 GSM8K and 64 MATH training questions. All tokens of an answer use the same number of loops
  (2, 3 or 4; 1 only with greedy decoding), including the prompt and the final answer, so all KV is exact.
  The proposal uses 4 loops for the prompt and the answer instead.
- Budget = loops x reasoning tokens. One trace per question goes up to 8192 loops; smaller budgets cut
  the same trace, then a common prefix asks for the boxed answer (at most 64 tokens, not in the budget).
- Sampling at temperature 0.7. 8 samples were planned. 3 loops lacks 44 traces and 2 loops lacks 186,
  because the jobs reached their retry limit. Long traces are the ones that are missing, so the results
  below use only samples 1-6, which are complete for every question and depth.
- Batched decoding agrees with one full pass: 99.5% of greedy tokens stay the top choice (4 and 2 loops,
  12 traces each).

## One loop count for all questions

Accuracy in %, 6 samples per question (loops actually used in brackets):

| Budget | 2 loops | 3 loops | 4 loops |
|---|---|---|---|
| 1024 | **67.1** (950) | 61.2 (1008) | 48.6 (1023) |
| 2048 | 76.7 (1474) | **77.2** (1712) | 72.3 (1890) |
| 4096 | 80.2 (2091) | **83.5** (2471) | 81.2 (2885) |
| 8192 | 83.3 (2843) | **87.2** (3260) | 84.9 (3983) |

Paired differences in points, 95% intervals over questions:

| Budget | 2 minus 4 | 2 minus 3 | 3 minus 4 |
|---|---|---|---|
| 1024 | +18.5 [+13.3, +24.0] | +5.9 [+2.2, +9.8] | +12.6 [+7.8, +17.8] |
| 2048 | +4.4 [+0.7, +8.3] | -0.5 [-3.8, +2.7] | +4.9 [+2.0, +8.2] |
| 4096 | -1.0 [-3.9, +1.8] | -3.3 [-6.3, -0.4] | +2.2 [0.0, +4.7] |
| 8192 | -1.6 [-4.4, +1.2] | -3.9 [-6.5, -1.3] | +2.3 [+0.3, +4.6] |

With greedy decoding (one trace) 2 loops is also clearly best at 1024 (70.3 / 64.8 / 53.1 for 2 / 3 / 4);
from 4096 on the three are within 1 point. One loop reaches only 40.6-46.1 at any budget.

## Choosing loops per question

Gain in points over the best single loop count. "Halves" chooses on 3 samples and scores on the other 3,
both ways (planned). "Leave one out" chooses on 5 and scores on 1 (added after seeing the data).

| Budget | Halves | Leave one out |
|---|---|---|
| 1024 | +0.9 [-0.4, +2.6] | +0.5 [-1.2, +2.5] |
| 2048 | +1.0 [-0.5, +2.7] | +1.6 [-0.7, +4.0] |
| 4096 | 0.0 [-1.6, +1.8] | +0.3 [-1.3, +2.0] |
| 8192 | -0.4 [-1.8, +1.0] | -0.3 [-2.0, +1.6] |

MATH alone at 2048 gives +2.3 [+0.5, +4.4] with halves but +0.3 [-3.4, +4.2] with leave one out; it is one
of 12 intervals, so it is not evidence of a gain.

Questions do differ: the difference between two depths varies over questions more than sampling noise
explains (2 vs 4 loops at 1024: variance 0.097 seen, 0.026 expected). Mostly this is how much the better depth
wins, not which depth wins. A perfect chooser could still gain a few points; 3-5 samples per question do
not find it, and a controller would have to predict it from the question.

## Conclusion

- Loops versus length is a real trade-off, but the budget decides it, not the question: 2 loops when the
  budget is tight, 3 otherwise. A lookup table does this; a controller per question is not justified.
- 4 loops, the training setting, is never the best choice here.
- Not tested: changing the loop count between tokens of one answer, other models, harder questions.
- Cost: 11.8 GPU hours including the trial, against 3-4 expected. Eight jobs were killed at the time limit
  and most of them lost their unfinished traces.

Tables: `ouro-depth-length/{greedy,sample}.json`; code: `experiments/ouro_depth_length{,_report}.py`
(`sample` needs `--samples 6`).

## Related work

Not found: a controller trained with RL that chooses per token between looping, writing and stopping on a
looped model given the remaining budget. Several papers were read only in part, so this is no proof of novelty.

| Paper | What it does | What it lacks |
|---|---|---|
| TaH2, [2609.35748](https://arxiv.org/abs/2609.35748) | loops per token from supervised labels; compares with non-looped models at equal compute | RL, budget input, length control |
| Dory, [2611.03998](https://arxiv.org/abs/2611.03998) | more loops shorten the output; second loop gains most per compute | a controller |
| ACTS, [2606.03965](https://arxiv.org/abs/2606.03965) | RL controller that sees the remaining token budget, frozen reasoner | a looped model |
| ALDER, [2611.40542](https://arxiv.org/abs/2611.40542) | RL for the number of loops, per question, video | chain of thought |
| LoopFormer, [2602.11451](https://arxiv.org/abs/2602.11451) | loops conditioned on a given budget | RL, length control |

Close to "a different sparse pathway in each loop" (abstract or search excerpt only):
LoopDAS [2612.15005](https://arxiv.org/abs/2612.15005) and The Cost of Pruning Looped Language Models
[2612.20448](https://arxiv.org/abs/2612.20448).
