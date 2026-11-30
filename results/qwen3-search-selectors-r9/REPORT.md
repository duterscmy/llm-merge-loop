# Qwen3-8B-Base merge + loop search (qwen3-search-selectors-r9)

Dense WikiText-2 test PPL: 7.00. Gates are (pass 1, pass 2) per merged layer; configurations are picked on WikiText-2 validation and reported on test.

## Training-free

| Candidate | Merged layers | Merge | Loop (1,1) | Best single-pass scale | Best gated loop | Gates | Val gated loop |
|---|---|---:|---:|---:|---:|---|---:|
| first@greedy-prev | 1+2 6+7 9+10 13+14 16+17 20+21 25+26 28+29 31+32 | 19.07 | 999.57 | 19.71 | 17.87 | (0.3,0.7) (0.3,0.7) (0.3,0.5) (0.4,0.6) (0.4,0.6) (0.3,0.7) (0.3,0.7) (0.3,0.7) (0.3,0.7) | 18.70 |
| second@greedy-next | 2+3 7+8 10+11 14+15 17+18 21+22 26+27 29+30 32+33 | 19.07 | 48.19 | 19.77 | 17.95 | (0.3,0.7) (0.4,0.6) (0.6,0.4) (0.4,0.6) (0.3,0.7) (0.7,0.3) (0.7,0.3) (0.7,0.3) (0.7,0.3) | 18.80 |
| first@xmerge-prev | 1+2 6+7 13+14 16+17 19+20 22+23 25+26 28+29 31+32 | 20.07 | 1071.80 | 20.73 | 19.20 | (0.3,0.7) (0.3,0.7) (0.4,0.6) (0.45,0.45) (0.3,0.7) (0.3,0.7) (0.3,0.7) (0.3,0.7) (0.3,0.7) | 20.07 |
| second@xmerge-next | 2+3 7+8 14+15 17+18 20+21 23+24 26+27 29+30 32+33 | 20.07 | 45.35 | 21.12 | 19.63 | (0.3,0.7) (0.4,0.6) (0.3,0.7) (0.3,0.7) (0.3,0.7) (0.6,0.4) (0.3,0.7) (0.7,0.3) (0.7,0.3) | 20.51 |
| first@greedy-next | 2+3 7+8 10+11 14+15 17+18 21+22 26+27 29+30 32+33 | 28.61 | 31.93 | 31.42 | 24.10 | (0.6,0.6) (0.6,0.6) (0.7,0.3) (0.6,0.6) (0.6,0.6) (0.5,0.5) (0.6,0.6) (0.6,0.6) (0.6,0.6) | 25.08 |
| first@bi-next | 2+3 7+8 14+15 17+18 20+21 23+24 26+27 31+32 34+35 | 26.46 | 42.41 | 28.27 | 25.15 | (0.3,0.7) (0.6,0.6) (0.3,0.7) (0.7,0.3) (0.7,0.3) (0.7,0.3) (0.7,0.3) (0.7,0.3) (0.6,0.6) | 26.32 |
| first@xmerge-next | 2+3 7+8 14+15 17+18 20+21 23+24 26+27 29+30 32+33 | 31.87 | 32.41 | 35.68 | 27.08 | (0.6,0.6) (0.6,0.6) (0.6,0.6) (0.6,0.6) (0.6,0.6) (0.6,0.6) (0.6,0.6) (0.6,0.6) (0.6,0.6) | 27.77 |
| first@bi-prev | 1+2 6+7 13+14 16+17 19+20 22+23 25+26 30+31 33+34 | 47.31 | 1690.52 | 51.47 | 40.22 | (0.3,0.7) (0.3,0.7) (0.4,0.6) (0.45,0.45) (0.4,0.6) (0.45,0.45) (0.4,0.6) (0.3,0.7) (0.4,0.6) | 43.12 |
| second@greedy-prev | 1+2 6+7 9+10 13+14 16+17 20+21 25+26 28+29 31+32 | 228.10 | 847.14 | 200.12 | 181.24 | (0.6,0.3) (0.4,0.4) (0.5,0.4) (0.6,0.3) (0.5,0.3) (0.5,0.3) (0.6,0.3) (0.6,0.3) (0.5,0.3) | 193.78 |
| second@bi-prev | 1+2 6+7 13+14 16+17 19+20 22+23 25+26 30+31 33+34 | 373.83 | 829.02 | 387.52 | 238.95 | (0.3,0.7) (0.6,0.6) (0.6,0.6) (0.5,0.5) (0.3,0.7) (0.3,0.7) (0.3,0.7) (0.6,0.6) (0.3,0.7) | 240.66 |
| second@xmerge-prev | 1+2 6+7 13+14 16+17 19+20 22+23 25+26 28+29 31+32 | 546.60 | 1268.72 | 539.63 | 316.82 | (0.3,0.7) (0.6,0.6) (0.6,0.6) (0.5,0.5) (0.3,0.7) (0.6,0.6) (0.3,0.7) (0.3,0.7) (0.3,0.7) | 318.52 |
| second@bi-next | 2+3 7+8 14+15 17+18 20+21 23+24 26+27 31+32 34+35 | 47.31 | 1075012.81 | 31.22 | 260750.48 | (0.3,0.3) (0.6,0.3) (0.6,0.3) (0.3,0.3) (0.3,0.3) (0.3,0.3) (0.3,0.3) (0.3,0.3) (0.5,0.3) | 256299.40 |

Best candidate by validation gated-loop PPL: first@greedy-prev.

## After distillation (C4, 2,000 steps × 256 tokens unless stopped early)

| Run | Test PPL | Best dev PPL | Step of best | Stop reason | Extra parameters |
|---|---:|---:|---:|---|---:|
| best.gate-lora64 | 11.82 | 16.13 | 1800 | budget | 6,541,585,152 total |
| best.gate-lora64.long | 11.12 | 15.22 | 9500 | dev_ppl_plateau | 6,541,585,152 total |
| best.gate-lora64.lr1e-4 | 11.83 | 15.96 | 1600 | budget | 6,541,585,152 total |
| best.gate | 13.50 | 18.32 | 1800 | budget | 6,454,291,200 total |
| best.gate-step | 12.44 | 17.05 | 2000 | budget | 6,454,364,928 total |
| best.gate.long | 11.25 | 15.41 | 8500 | dev_ppl_plateau | 6,454,291,200 total |
| best.gate.lr1e-4 | 11.86 | 16.08 | 2000 | budget | 6,454,291,200 total |
| best.gate.lr2e-5 | 12.42 | 16.97 | 2000 | budget | 6,454,291,200 total |
| best.gate.lr5e-5 | 11.81 | 16.18 | 1600 | budget | 6,454,291,200 total |
| best.gate10 | 13.39 | 17.84 | 1800 | budget | 6,454,291,200 total |
| best.loop | 23.56 | 26.99 | 1800 | dev_ppl_plateau | 6,454,217,472 total |
| best.merge-gate | 13.78 | 18.44 | 2000 | budget | 6,454,254,336 total |
| best.merge-lora128 | 11.81 | 16.01 | 2000 | budget | 6,541,548,288 total |
| best.merge-lora128.long | 11.17 | 15.37 | 9000 | dev_ppl_plateau | 6,541,548,288 total |
| best.merge-lora128.lr1e-4 | 11.93 | 16.06 | 2000 | budget | 6,541,548,288 total |
| best.merge | 14.59 | 19.92 | 1600 | dev_ppl_plateau | 6,454,217,472 total |
| best.merge.long | 11.36 | 15.63 | 7500 | dev_ppl_plateau | 6,454,217,472 total |
| best.merge.lr1e-4 | 11.89 | 16.05 | 2000 | budget | 6,454,217,472 total |
| best.merge.lr2e-5 | 12.48 | 17.06 | 1800 | budget | 6,454,217,472 total |
| best.merge.lr5e-5 | 11.84 | 16.17 | 2000 | budget | 6,454,217,472 total |

`baseline.*` uses the original CoMe merge (BI, WikiText-2 calibration); `best.*` uses the best candidate above. `merge` = no loop, `merge-gate` / `merge-lora128` = no loop but with a trainable gate (plus rank-128 LoRA) on the single pass, `loop` = plain loop, `gate10` = gates initialised at (1,0), `gate` = gates initialised at the validation-selected values, `gate-step` adds step embeddings, `gate-lora64` adds zero-initialised rank-64 per-pass LoRA.
