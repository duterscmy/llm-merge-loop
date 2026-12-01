# Qwen3-8B-Base merge + loop search (llama2-check-smoke)

Dense WikiText-2 test PPL: 5.09. Gates are (pass 1, pass 2) per merged layer; configurations are picked on WikiText-2 validation and reported on test.

## Training-free

| Candidate | Merged layers | Merge | Loop (1,1) | Best single-pass scale | Best gated loop | Gates | Val gated loop |
|---|---|---:|---:|---:|---:|---|---:|
| second@greedy-next | 12+13 24+25 27+28 | 5.89 | 7.41 | 5.90 | 5.91 | (0.7,0.3) (0.7,0.3) (0.7,0.3) | 5.02 |
| first@greedy-prev | 11+12 23+24 26+27 | 5.89 | 6.65 | 5.92 | 5.92 | (0.7,0.3) (0.7,0.3) (0.7,0.3) | 5.03 |
| come | 20+21 22+23 25+26 | 5.86 | 7.07 | 5.88 | 5.86 | (0.7,0.3) (0.7,0.3) (0.7,0.3) | 5.06 |
| second@greedy-prev | 11+12 23+24 26+27 | 6.30 | 7.17 | 6.27 | 6.24 | (0.4,0.5) (0.4,0.5) (0.4,0.5) | 5.10 |
| first@come | 20+21 22+23 25+26 | 6.33 | 7.06 | 6.39 | 6.36 | (0.7,0.3) (0.7,0.3) (0.7,0.3) | 5.39 |
| second@come | 20+21 22+23 25+26 | 6.63 | 7.38 | 6.67 | 6.63 | (0.7,0.3) (0.7,0.3) (0.7,0.3) | 5.72 |
| first@greedy-next | 12+13 24+25 27+28 | 6.72 | 7.92 | 6.70 | 6.68 | (0.45,0.45) (0.45,0.45) (0.45,0.45) | 5.74 |

Best candidate by validation gated-loop PPL: second@greedy-next.

## After distillation (C4, 2,000 steps × 256 tokens unless stopped early)

| Run | Test PPL | Best dev PPL | Step of best | Stop reason | Extra parameters |
|---|---:|---:|---:|---|---:|
| best.gate | 6.45 | 12.89 | 20 | budget | 6,131,290,112 total |
| best.merge-gate | 6.45 | 12.81 | 20 | budget | 6,131,277,824 total |
| best.merge | 6.45 | 12.81 | 20 | budget | 6,131,265,536 total |
| come.gate | 6.40 | 13.53 | 20 | budget | 6,131,290,112 total |
| come.loop | 8.24 | 16.77 | 20 | budget | 6,131,265,536 total |
| come.merge-gate | 6.36 | 13.38 | 20 | budget | 6,131,277,824 total |
| come.merge | 6.36 | 13.38 | 20 | budget | 6,131,265,536 total |

`baseline.*` uses the original CoMe merge (BI, WikiText-2 calibration); `best.*` uses the best candidate above. `merge` = no loop, `merge-gate` / `merge-lora128` = no loop but with a trainable gate (plus rank-128 LoRA) on the single pass, `loop` = plain loop, `gate10` = gates initialised at (1,0), `gate` = gates initialised at the validation-selected values, `gate-step` adds step embeddings, `gate-lora64` adds zero-initialised rank-64 per-pass LoRA.
