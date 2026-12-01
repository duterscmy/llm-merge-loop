# Qwen3-8B-Base merge + loop search (llama2-check)

Dense WikiText-2 test PPL: 5.47. Gates are (pass 1, pass 2) per merged layer; configurations are picked on WikiText-2 validation and reported on test.

## Training-free

| Candidate | Merged layers | Merge | Loop (1,1) | Best single-pass scale | Best gated loop | Gates | Val gated loop |
|---|---|---:|---:|---:|---:|---|---:|
| come | 23+24 26+27 28+29 | 6.31 | 7.09 | 6.34 | 6.20 | (0.5,0.5) (0.6,0.6) (0.6,0.6) | 6.34 |
| first@come | 23+24 26+27 28+29 | 7.05 | 7.67 | 7.17 | 7.00 | (0.6,0.6) (0.6,0.6) (0.6,0.6) | 7.21 |
| second@come | 23+24 26+27 28+29 | 7.23 | nan | 7.33 | nan | (1,1) (1,1) (1,1) | nan |
| first@greedy-prev | 11+12 23+24 26+27 | 6.48 | 7.29 | 6.51 | 6.50 | (0.7,0.3) (0.3,0.7) (0.7,0.3) | 6.64 |
| second@greedy-prev | 11+12 23+24 26+27 | 6.58 | 7.65 | 6.56 | 6.52 | (0.5,0.4) (0.6,0.4) (0.5,0.5) | 6.65 |
| first@greedy-next | 12+13 24+25 27+28 | 7.46 | 8.76 | 7.43 | 7.36 | (0.4,0.5) (0.4,0.5) (0.4,0.6) | 7.51 |
| second@greedy-next | 12+13 24+25 27+28 | 6.48 | 8.10 | 6.48 | 8.10 | (1,1) (1,1) (1,1) | nan |

Best candidate by validation gated-loop PPL: come.

## After distillation (C4, 2,000 steps × 256 tokens unless stopped early)

| Run | Test PPL | Best dev PPL | Step of best | Stop reason | Extra parameters |
|---|---:|---:|---:|---|---:|
| come.gate | 6.07 | 12.93 | 600 | dev_ppl_plateau | 6,131,290,112 total |
| come.gate.lr1e-5 | 6.13 | 12.96 | 1000 | dev_ppl_plateau | 6,131,290,112 total |
| come.gate.lr2e-5 | 6.10 | 12.93 | 600 | dev_ppl_plateau | 6,131,290,112 total |
| come.gate.lr5e-5.seed1 | 6.11 | 13.05 | 200 | dev_ppl_plateau | 6,131,290,112 total |
| come.gate.lr5e-5.seed2 | 6.07 | 12.97 | 400 | dev_ppl_plateau | 6,131,290,112 total |
| come.gate.lr5e-5.seed3 | 6.06 | 13.08 | 800 | dev_ppl_plateau | 6,131,290,112 total |
| come.gate.lr5e-6 | 6.16 | 13.00 | 600 | dev_ppl_plateau | 6,131,290,112 total |
| come.loop | 6.34 | 13.49 | 600 | dev_ppl_plateau | 6,131,265,536 total |
| come.merge-gate | 6.16 | 12.89 | 200 | dev_ppl_plateau | 6,131,277,824 total |
| come.merge | 6.16 | 12.90 | 200 | dev_ppl_plateau | 6,131,265,536 total |
| come.merge.lr1e-5 | 6.19 | 13.12 | 1600 | dev_ppl_plateau | 6,131,265,536 total |
| come.merge.lr2e-5 | 6.15 | 12.92 | 600 | dev_ppl_plateau | 6,131,265,536 total |
| come.merge.lr5e-5.seed1 | 6.16 | 13.08 | 200 | dev_ppl_plateau | 6,131,265,536 total |
| come.merge.lr5e-5.seed2 | 6.15 | 13.04 | 200 | dev_ppl_plateau | 6,131,265,536 total |
| come.merge.lr5e-5.seed3 | 6.10 | 13.00 | 1200 | dev_ppl_plateau | 6,131,265,536 total |
| come.merge.lr5e-6 | 6.25 | 13.34 | 1800 | dev_ppl_plateau | 6,131,265,536 total |
| drop.gate | 6.29 | 12.33 | 400 | dev_ppl_plateau | 6,131,290,112 total |
| drop.merge | 6.29 | 12.42 | 400 | dev_ppl_plateau | 6,131,265,536 total |

`baseline.*` uses the original CoMe merge (BI, WikiText-2 calibration); `best.*` uses the best candidate above. `merge` = no loop, `merge-gate` / `merge-lora128` = no loop but with a trainable gate (plus rank-128 LoRA) on the single pass, `loop` = plain loop, `gate10` = gates initialised at (1,0), `gate` = gates initialised at the validation-selected values, `gate-step` adds step embeddings, `gate-lora64` adds zero-initialised rank-64 per-pass LoRA.
