# Qwen3-8B-Base merge + loop search (qwen3-search-selectors-r6)

Dense WikiText-2 test PPL: 7.00. Gates are (pass 1, pass 2) per merged layer; configurations are picked on WikiText-2 validation and reported on test.

## Training-free

| Candidate | Merged layers | Merge | Loop (1,1) | Best single-pass scale | Best gated loop | Gates | Val gated loop |
|---|---|---:|---:|---:|---:|---|---:|
| second@greedy-next | 2+3 10+11 14+15 17+18 21+22 26+27 | 10.94 | 22.11 | 10.94 | 10.57 | (0.3,0.7) (0.6,0.3) (0.3,0.7) (0.4,0.5) (0.4,0.5) (0.7,0.3) | 11.06 |
| first@greedy-prev | 1+2 9+10 13+14 16+17 20+21 25+26 | 10.94 | 19.61 | 11.00 | 10.66 | (0.7,0.3) (0.6,0.3) (0.6,0.4) (0.7,0.3) (0.3,0.7) (0.7,0.3) | 11.09 |
| second@bi-next | 2+3 14+15 17+18 20+21 26+27 31+32 | 11.17 | 23.47 | 11.19 | 11.14 | (0.3,0.7) (0.3,0.7) (0.3,0.7) (0.6,0.3) (0.7,0.3) (0.6,0.3) | 11.70 |
| first@bi-prev | 1+2 13+14 16+17 19+20 25+26 30+31 | 11.17 | 15.52 | 11.25 | 11.16 | (0.7,0.3) (0.3,0.7) (0.7,0.3) (0.7,0.3) (0.7,0.3) (0.7,0.3) | 11.70 |
| second@greedy-prev | 1+2 9+10 13+14 16+17 20+21 25+26 | 14.01 | 19.69 | 13.12 | 11.64 | (0.3,0.7) (0.3,0.7) (0.5,0.4) (0.4,0.5) (0.4,0.5) (0.45,0.45) | 11.94 |
| first@bi-next | 2+3 14+15 17+18 20+21 26+27 31+32 | 11.90 | 16.52 | 12.02 | 11.89 | (0.3,0.7) (0.7,0.3) (0.7,0.3) (0.7,0.3) (0.7,0.3) (0.7,0.3) | 12.35 |
| first@xmerge-prev | 1+2 16+17 19+20 25+26 28+29 31+32 | 12.04 | 17.00 | 12.28 | 12.02 | (0.6,0.6) (0.7,0.3) (0.7,0.3) (0.3,0.7) (0.7,0.3) (0.6,0.6) | 12.52 |
| first@greedy-next | 2+3 10+11 14+15 17+18 21+22 26+27 | 12.19 | 19.99 | 12.26 | 12.15 | (0.7,0.3) (0.6,0.3) (0.3,0.7) (0.6,0.4) (0.6,0.3) (0.7,0.3) | 12.65 |
| second@bi-prev | 1+2 13+14 16+17 19+20 25+26 30+31 | 14.13 | 21.38 | 13.41 | 12.37 | (0.3,0.7) (0.45,0.45) (0.3,0.7) (0.5,0.4) (0.3,0.7) (0.3,0.7) | 12.80 |
| second@xmerge-next | 2+3 17+18 20+21 26+27 29+30 32+33 | 12.04 | 24.61 | 12.27 | 12.29 | (0.3,0.7) (0.3,0.7) (0.3,0.7) (0.7,0.3) (0.7,0.3) (0.7,0.3) | 12.82 |
| second@xmerge-prev | 1+2 16+17 19+20 25+26 28+29 31+32 | 15.42 | 22.20 | 15.12 | 13.83 | (0.3,0.7) (0.4,0.6) (0.6,0.4) (0.3,0.7) (0.3,0.7) (0.6,0.4) | 14.15 |
| first@xmerge-next | 2+3 17+18 20+21 26+27 29+30 32+33 | 15.38 | 18.80 | 15.98 | 15.08 | (0.6,0.6) (0.7,0.3) (0.6,0.6) (0.6,0.6) (0.6,0.6) (0.7,0.3) | 15.62 |

Best candidate by validation gated-loop PPL: second@greedy-next.

## After distillation (C4, 2,000 steps × 256 tokens unless stopped early)

| Run | Test PPL | Best dev PPL | Step of best | Stop reason | Extra parameters |
|---|---:|---:|---:|---|---:|
| best.gate-lora64 | 9.13 | 12.50 | 1200 | dev_ppl_plateau | 7,091,301,888 total |
| best.gate-lora64.lr1e-4 | 9.20 | 12.44 | 2000 | budget | 7,091,301,888 total |
| best.gate | 9.76 | 13.27 | 2000 | dev_ppl_plateau | 7,033,105,920 total |
| best.gate-step | 9.31 | 12.70 | 1200 | dev_ppl_plateau | 7,033,155,072 total |
| best.gate.lr1e-4 | 9.21 | 12.50 | 1800 | budget | 7,033,105,920 total |
| best.gate.lr2e-5 | 9.35 | 12.80 | 1200 | dev_ppl_plateau | 7,033,105,920 total |
| best.gate.lr5e-5 | 9.13 | 12.50 | 1200 | dev_ppl_plateau | 7,033,105,920 total |
| best.gate10 | 9.84 | 13.31 | 2000 | budget | 7,033,105,920 total |
| best.loop | 14.43 | 18.74 | 1800 | budget | 7,033,056,768 total |
| best.merge-gate | 9.92 | 13.44 | 1800 | budget | 7,033,081,344 total |
| best.merge-lora128 | 9.15 | 12.50 | 1800 | dev_ppl_plateau | 7,091,277,312 total |
| best.merge-lora128.lr1e-4 | 9.22 | 12.52 | 1600 | budget | 7,091,277,312 total |
| best.merge | 10.18 | 13.87 | 1400 | dev_ppl_plateau | 7,033,056,768 total |
| best.merge.lr1e-4 | 9.22 | 12.54 | 1800 | budget | 7,033,056,768 total |
| best.merge.lr2e-5 | 9.40 | 12.91 | 1600 | dev_ppl_plateau | 7,033,056,768 total |
| best.merge.lr5e-5 | 9.16 | 12.56 | 1200 | dev_ppl_plateau | 7,033,056,768 total |

`baseline.*` uses the original CoMe merge (BI, WikiText-2 calibration); `best.*` uses the best candidate above. `merge` = no loop, `merge-gate` / `merge-lora128` = no loop but with a trainable gate (plus rank-128 LoRA) on the single pass, `loop` = plain loop, `gate10` = gates initialised at (1,0), `gate` = gates initialised at the validation-selected values, `gate-step` adds step embeddings, `gate-lora64` adds zero-initialised rank-64 per-pass LoRA.
