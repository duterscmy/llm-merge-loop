"""E2 ablation: copy a trained checkpoint but put back the exit gate (early_exit_gate.*) of another checkpoint.
  python experiments/ouro_swap_gate.py <trained>/model.safetensors <gate source>/model.safetensors <out>/model.safetensors
"""
import sys

from safetensors import safe_open
from safetensors.torch import save_file

trained, source, out = sys.argv[1:4]
with safe_open(trained, "pt") as f:
    meta = f.metadata()
    tensors = {k: f.get_tensor(k) for k in f.keys()}
with safe_open(source, "pt") as g:
    swapped = [k for k in g.keys() if "early_exit_gate" in k]
    for k in swapped:
        assert k in tensors and tensors[k].shape == g.get_tensor(k).shape, k
        tensors[k] = g.get_tensor(k)
assert swapped, "no gate tensors found"
save_file(tensors, out, metadata=meta)
print("swapped", swapped)
