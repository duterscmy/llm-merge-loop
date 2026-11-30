# Qwen3-8B-Base 36→33: merge + loop search

Dense WikiText-2 test PPL: 6.70. Gates are (pass 1, pass 2) per merged layer; configurations are picked on WikiText-2 validation and reported on test.

## Training-free

| Candidate | Merged layers | Merge | Loop (1,1) | Best single-pass scale | Best gated loop | Gates | Val gated loop |
|---|---|---:|---:|---:|---:|---|---:|
| first@come-bi-wiki | 15+16 17+18 27+28 | 8.12 | 10.75 | 8.12 | 8.18 | (0.45,0.45) (0.45,0.45) (0.45,0.45) | 5.94 |
| second@come-bi-wiki | 15+16 17+18 27+28 | 8.47 | 14.58 | 8.47 | 8.44 | (0.4,0.4) (0.4,0.4) (0.4,0.4) | 6.05 |
| come-bi-wiki | 15+16 17+18 27+28 | 12.28 | 62.84 | 9.34 | 9.12 | (0.3,0.3) (0.3,0.3) (0.3,0.3) | 6.42 |
| mean@come-bi-wiki | 15+16 17+18 27+28 | 9.79 | 9.64 | 9.79 | 9.64 | (1,1) (1,1) (1,1) | 6.86 |

Best candidate by validation gated-loop PPL: first@come-bi-wiki.

## After distillation (C4, 2,000 steps × 256 tokens unless stopped early)

| Run | Test PPL | Best dev PPL | Step of best | Stop reason | Extra parameters |
|---|---:|---:|---:|---|---:|
| baseline.gate-lora64 | 9.16 | 12.98 | 20 | budget | 7,641,018,624 total |
| baseline.gate | 9.31 | 13.23 | 20 | budget | 7,611,920,640 total |
| baseline.gate-step | 9.22 | 13.11 | 20 | budget | 7,611,945,216 total |
| baseline.gate10 | 11.12 | 15.25 | 20 | budget | 7,611,920,640 total |
| baseline.loop | 41.67 | 51.30 | 20 | budget | 7,611,896,064 total |
| baseline.merge | 11.22 | 15.38 | 10 | budget | 7,611,896,064 total |
| best.gate-lora64 | 8.43 | 12.17 | 20 | budget | 7,641,018,624 total |
| best.gate | 8.46 | 12.20 | 20 | budget | 7,611,920,640 total |
| best.gate-step | 8.43 | 12.16 | 20 | budget | 7,611,945,216 total |
| best.gate10 | 8.45 | 12.29 | 10 | budget | 7,611,920,640 total |
| best.loop | 11.16 | 15.79 | 20 | budget | 7,611,896,064 total |
| best.merge | 8.44 | 12.29 | 10 | budget | 7,611,896,064 total |

`baseline.*` uses the original CoMe merge (BI, WikiText-2 calibration); `best.*` uses the best candidate above. `merge` = no loop, `loop` = plain loop, `gate10` = gates initialised at (1,0), `gate` = gates initialised at the validation-selected values, `gate-step` adds step embeddings, `gate-lora64` adds zero-initialised rank-64 per-pass LoRA.
