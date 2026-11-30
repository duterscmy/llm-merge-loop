# Qwen3-8B-Base merge + loop search (qwen3-search-selectors)

Dense WikiText-2 test PPL: 7.00. Gates are (pass 1, pass 2) per merged layer; configurations are picked on WikiText-2 validation and reported on test.

## Training-free

| Candidate | Merged layers | Merge | Loop (1,1) | Best single-pass scale | Best gated loop | Gates | Val gated loop |
|---|---|---:|---:|---:|---:|---|---:|
| first@greedy-prev | 1+2 16+17 20+21 | 7.95 | 9.10 | 7.97 | 7.94 | (0.7,0.3) (0.7,0.3) (0.6,0.4) | 8.35 |
| second@greedy-next | 2+3 17+18 21+22 | 7.95 | 12.10 | 7.94 | 7.96 | (0.3,0.7) (0.6,0.3) (0.5,0.4) | 8.37 |
| second@greedy-prev | 1+2 16+17 20+21 | 9.18 | 10.42 | 8.66 | 8.30 | (0.3,0.7) (0.3,0.7) (0.4,0.4) | 8.64 |
| first@greedy-next | 2+3 17+18 21+22 | 8.49 | 9.69 | 8.49 | 8.48 | (0.7,0.3) (0.6,0.4) (0.6,0.3) | 8.93 |
| first@xmerge-prev | 16+17 25+26 31+32 | 8.99 | 11.23 | 9.02 | 9.02 | (0.7,0.3) (0.6,0.3) (0.7,0.3) | 9.44 |
| second@xmerge-next | 17+18 26+27 32+33 | 8.99 | 11.56 | 9.02 | 9.05 | (0.3,0.7) (0.7,0.3) (0.7,0.3) | 9.48 |
| second@bi-prev | 16+17 25+26 30+31 | 9.12 | 11.32 | 9.13 | 9.12 | (0.6,0.3) (0.7,0.3) (0.7,0.3) | 9.57 |
| second@xmerge-prev | 16+17 25+26 31+32 | 9.16 | 11.68 | 9.14 | 9.16 | (0.4,0.5) (0.6,0.3) (0.6,0.3) | 9.60 |
| second@bi-next | 17+18 26+27 31+32 | 9.29 | 12.17 | 9.29 | 9.31 | (0.6,0.3) (0.7,0.3) (0.6,0.3) | 9.79 |
| first@bi-prev | 16+17 25+26 30+31 | 9.29 | 11.42 | 9.34 | 9.33 | (0.6,0.3) (0.7,0.3) (0.7,0.3) | 9.80 |
| mean@greedy-prev | 1+2 16+17 20+21 | 10.45 | 9.87 | 11.20 | 9.72 | (1,1) (0.4,0.6) (1,1) | 10.11 |
| mean@greedy-next | 2+3 17+18 21+22 | 9.77 | 9.67 | 9.81 | 9.66 | (0.6,0.6) (1,1) (0.6,0.6) | 10.12 |
| first@bi-next | 17+18 26+27 31+32 | 9.71 | 12.00 | 9.71 | 9.70 | (0.6,0.3) (0.7,0.3) (0.6,0.3) | 10.13 |
| first@xmerge-next | 17+18 26+27 32+33 | 10.32 | 12.02 | 10.43 | 10.34 | (0.7,0.3) (0.7,0.3) (0.6,0.6) | 10.76 |
| mean@xmerge-prev | 16+17 25+26 31+32 | 11.24 | 10.80 | 11.33 | 10.55 | (0.3,0.7) (1,1) (1,1) | 11.01 |
| mean@bi-prev | 16+17 25+26 30+31 | 11.80 | 11.14 | 11.94 | 10.85 | (0.3,0.7) (1,1) (1,1) | 11.37 |
| mean@bi-next | 17+18 26+27 31+32 | 11.84 | 11.50 | 11.95 | 11.35 | (0.6,0.4) (1,1) (1,1) | 11.87 |
| mean@xmerge-next | 17+18 26+27 32+33 | 14.08 | 13.14 | 14.26 | 13.00 | (0.6,0.4) (1,1) (1,1) | 13.54 |

Best candidate by validation gated-loop PPL: first@greedy-prev.

## After distillation (C4, 2,000 steps × 256 tokens unless stopped early)

| Run | Test PPL | Best dev PPL | Step of best | Stop reason | Extra parameters |
|---|---:|---:|---:|---|---:|
| best.gate-lora64 | 7.59 | 11.14 | 1200 | dev_ppl_plateau | 7,641,018,624 total |
| best.gate-lora64.long | 7.58 | 11.02 | 2000 | dev_ppl_plateau | 7,641,018,624 total |
| best.gate | 7.81 | 11.26 | 2000 | dev_ppl_plateau | 7,611,920,640 total |
| best.gate-step | 7.64 | 11.09 | 1200 | dev_ppl_plateau | 7,611,945,216 total |
| best.gate.long | 7.58 | 11.02 | 2000 | dev_ppl_plateau | 7,611,920,640 total |
| best.gate.lr1e-4 | 7.59 | 11.00 | 1200 | dev_ppl_plateau | 7,611,920,640 total |
| best.gate.lr2e-5 | 7.68 | 11.21 | 1800 | dev_ppl_plateau | 7,611,920,640 total |
| best.gate.lr5e-5 | 7.59 | 11.09 | 1200 | dev_ppl_plateau | 7,611,920,640 total |
| best.gate10 | 7.79 | 11.25 | 1600 | budget | 7,611,920,640 total |
| best.loop | 8.58 | 11.73 | 1600 | dev_ppl_plateau | 7,611,896,064 total |
| best.merge-gate | 7.80 | 11.29 | 1800 | budget | 7,611,908,352 total |
| best.merge-lora128 | 7.62 | 11.12 | 600 | dev_ppl_plateau | 7,641,006,336 total |
| best.merge-lora128.long | 7.63 | 11.01 | 500 | dev_ppl_plateau | 7,641,006,336 total |
| best.merge | 7.85 | 11.40 | 1000 | dev_ppl_plateau | 7,611,896,064 total |
| best.merge.long | 7.59 | 11.04 | 2000 | dev_ppl_plateau | 7,611,896,064 total |
| best.merge.lr1e-4 | 7.60 | 10.89 | 1200 | dev_ppl_plateau | 7,611,896,064 total |
| best.merge.lr2e-5 | 7.66 | 11.23 | 1200 | dev_ppl_plateau | 7,611,896,064 total |
| best.merge.lr5e-5 | 7.60 | 11.08 | 1200 | dev_ppl_plateau | 7,611,896,064 total |

`baseline.*` uses the original CoMe merge (BI, WikiText-2 calibration); `best.*` uses the best candidate above. `merge` = no loop, `merge-gate` / `merge-lora128` = no loop but with a trainable gate (plus rank-128 LoRA) on the single pass, `loop` = plain loop, `gate10` = gates initialised at (1,0), `gate` = gates initialised at the validation-selected values, `gate-step` adds step embeddings, `gate-lora64` adds zero-initialised rank-64 per-pass LoRA.
