# Qwen3-8B-Base merge + loop search (qwen3-search)

Dense WikiText-2 test PPL: 7.00. Gates are (pass 1, pass 2) per merged layer; configurations are picked on WikiText-2 validation and reported on test.

## Training-free

| Candidate | Merged layers | Merge | Loop (1,1) | Best single-pass scale | Best gated loop | Gates | Val gated loop |
|---|---|---:|---:|---:|---:|---|---:|
| first@come-sleb-wiki | 15+16 17+18 20+21 | 8.17 | 10.58 | 8.17 | 8.11 | (0.3,0.7) (0.4,0.5) (0.3,0.7) | 8.52 |
| second@come-sleb-wiki | 15+16 17+18 20+21 | 8.37 | 15.31 | 8.31 | 8.29 | (0.3,0.3) (0.3,0.5) (0.5,0.3) | 8.70 |
| first@come-bi-wiki | 15+16 17+18 27+28 | 8.45 | 11.19 | 8.46 | 8.45 | (0.6,0.3) (0.6,0.3) (0.3,0.7) | 8.87 |
| second@come-bi-wiki | 15+16 17+18 27+28 | 8.74 | 17.56 | 8.67 | 8.69 | (0.35,0.35) (0.5,0.3) (0.3,0.5) | 9.11 |
| come-bi-wiki-minmax0.7 | 15+16 17+18 27+28 | 10.44 | 16.48 | 9.32 | 9.05 | (0.3,0.3) (0.3,0.3) (0.3,0.5) | 9.53 |
| come-bi-wiki | 15+16 17+18 27+28 | 11.27 | 44.27 | 9.46 | 9.29 | (0.3,0.3) (0.3,0.3) (0.5,0.3) | 9.76 |
| come-bi-wiki-psu2 | 15+16 17+18 27+28 | 11.26 | 43.22 | 9.47 | 9.29 | (0.3,0.3) (0.3,0.3) (0.4,0.4) | 9.76 |
| mean@come-sleb-wiki | 15+16 17+18 20+21 | 9.48 | 9.39 | 9.50 | 9.33 | (0.6,0.6) (1,1) (0.6,0.6) | 9.79 |
| mean@come-bi-wiki | 15+16 17+18 27+28 | 9.99 | 9.82 | 10.03 | 9.68 | (0.5,0.5) (0.6,0.6) (1,1) | 10.15 |
| come-sleb-wiki | 15+16 17+18 20+21 | 12.03 | 41.01 | 10.15 | 9.90 | (0.3,0.3) (0.3,0.3) (0.3,0.3) | 10.42 |
| second@come-bi-c4 | 26+27 30+31 32+33 | 10.20 | 13.69 | 10.25 | 10.27 | (0.7,0.3) (0.7,0.3) (0.7,0.3) | 10.72 |
| first@come-bi-c4 | 26+27 30+31 32+33 | 12.98 | 15.43 | 13.33 | 12.94 | (0.6,0.6) (0.6,0.6) (0.7,0.3) | 13.42 |
| come-bi-c4 | 26+27 30+31 32+33 | 14.28 | 31.96 | 13.98 | 14.11 | (0.6,0.3) (0.6,0.3) (0.5,0.3) | 14.47 |
| mean@come-bi-c4 | 26+27 30+31 32+33 | 24.27 | 18.98 | 25.25 | 18.98 | (1,1) (1,1) (1,1) | 19.58 |

Best candidate by validation gated-loop PPL: first@come-sleb-wiki.

## After distillation (C4, 2,000 steps × 256 tokens unless stopped early)

| Run | Test PPL | Best dev PPL | Step of best | Stop reason | Extra parameters |
|---|---:|---:|---:|---|---:|
| baseline.gate-lora64 | 7.90 | 10.87 | 1200 | dev_ppl_plateau | 7,641,018,624 total |
| baseline.gate | 8.55 | 12.08 | 2000 | dev_ppl_plateau | 7,611,920,640 total |
| baseline.gate-step | 8.29 | 11.60 | 1200 | dev_ppl_plateau | 7,611,945,216 total |
| baseline.gate10 | 8.94 | 12.40 | 2000 | budget | 7,611,920,640 total |
| baseline.loop | 18.44 | 20.55 | 1800 | budget | 7,611,896,064 total |
| baseline.merge-gate | 9.17 | 12.75 | 2000 | budget | 7,611,908,352 total |
| baseline.merge-lora128 | 7.96 | 11.02 | 1200 | dev_ppl_plateau | 7,641,006,336 total |
| baseline.merge | 9.97 | 13.64 | 2000 | budget | 7,611,896,064 total |
| best.gate-lora64 | 7.76 | 10.87 | 600 | dev_ppl_plateau | 7,641,018,624 total |
| best.gate | 7.93 | 11.19 | 1600 | dev_ppl_plateau | 7,611,920,640 total |
| best.gate-step | 7.77 | 10.91 | 1600 | budget | 7,611,945,216 total |
| best.gate10 | 7.98 | 11.30 | 1800 | dev_ppl_plateau | 7,611,920,640 total |
| best.loop | 9.23 | 12.42 | 1800 | dev_ppl_plateau | 7,611,896,064 total |
| best.merge-gate | 8.01 | 11.39 | 1800 | budget | 7,611,908,352 total |
| best.merge-lora128 | 7.78 | 10.92 | 600 | dev_ppl_plateau | 7,641,006,336 total |
| best.merge | 8.07 | 11.48 | 1400 | dev_ppl_plateau | 7,611,896,064 total |

`baseline.*` uses the original CoMe merge (BI, WikiText-2 calibration); `best.*` uses the best candidate above. `merge` = no loop, `merge-gate` / `merge-lora128` = no loop but with a trainable gate (plus rank-128 LoRA) on the single pass, `loop` = plain loop, `gate10` = gates initialised at (1,0), `gate` = gates initialised at the validation-selected values, `gate-step` adds step embeddings, `gate-lora64` adds zero-initialised rank-64 per-pass LoRA.
