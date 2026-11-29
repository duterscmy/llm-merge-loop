"""Per-pass modules that soften repeated execution of a merged (shared) layer.

Three optional pieces, all indexed by (merged physical layer, pass):

* gate: per-channel scale on the residual update a pass writes,
  ``h_out = h_in + gate * (layer(h_in) - h_in)``. With gates (1, 0) the looped
  model is exactly the merged model.
* step embedding: a learned vector added to a pass's input, zero-initialised.
* LoRA: a low-rank delta on every linear weight of the shared layer, one per
  pass, optionally initialised from the truncated SVD of
  ``W_original_layer - W_merged`` (Relaxed Recursive Transformers).

The shared layer's own state dict is left untouched (LoRA uses forward hooks).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .execution_plan import leaf_count


def _flatten(item: Any) -> list[int]:
    if isinstance(item, list):
        return [leaf for child in item for leaf in _flatten(child)]
    return [item]


def _key(index: int, pass_index: int, name: str) -> str:
    return f"{index}|{pass_index}|{name.replace('.', '/')}"


class LoopAdapters(nn.Module):
    def __init__(self, model, mapping: list[Any], gate_init: Sequence[float] | None = None,
                 step_embedding: bool = False, lora_rank: int = 0, single_pass: bool = False):
        super().__init__()
        hidden = model.config.hidden_size
        self.groups = {index: _flatten(item) for index, item in enumerate(mapping)
                       if leaf_count(item) > 1}
        # single_pass: the merged layer runs once (no loop) but keeps its gate/LoRA. This is
        # the control that separates "extra trainable adapters" from "a second pass".
        if single_pass:
            self.groups = {index: originals[:1] for index, originals in self.groups.items()}
        self.lora_rank = lora_rank
        self.active: tuple[int, int] | None = None
        self.gate = nn.ParameterDict()
        self.step = nn.ParameterDict()
        self.lora_down = nn.ParameterDict()
        self.lora_up = nn.ParameterDict()
        self._hooks = []
        # gate_init is either one value per pass (shared by all merged layers) or the
        # concatenation of per-pass values for every merged layer in order.
        total = sum(len(originals) for originals in self.groups.values())
        per_layer = gate_init is not None and len(gate_init) == total and len(self.groups) > 1
        offset = 0
        for index, originals in self.groups.items():
            passes = len(originals)
            if gate_init is not None:
                values = list(gate_init[offset:offset + passes]) if per_layer else list(gate_init)
                offset += passes
                if len(values) != passes:
                    raise ValueError(f"Need {passes} gate values for layer {index}")
                self.gate[str(index)] = nn.Parameter(
                    torch.tensor(values, dtype=torch.float32)[:, None].repeat(1, hidden))
            if step_embedding:
                self.step[str(index)] = nn.Parameter(torch.zeros(passes, hidden))
            if lora_rank:
                for name, module in model.model.layers[index].named_modules():
                    if not isinstance(module, nn.Linear):
                        continue
                    rank = min(lora_rank, module.in_features, module.out_features)
                    for pass_index in range(passes):
                        down = torch.empty(rank, module.in_features)
                        nn.init.kaiming_uniform_(down, a=math.sqrt(5))
                        key = _key(index, pass_index, name)
                        self.lora_down[key] = nn.Parameter(down)
                        self.lora_up[key] = nn.Parameter(torch.zeros(module.out_features, rank))
                    self._hooks.append(module.register_forward_hook(self._lora_hook(index, name)))

    def _lora_hook(self, index: int, name: str):
        def hook(module, inputs, output):
            if self.active is None or self.active[0] != index:
                return None
            key = _key(index, self.active[1], name)
            delta = F.linear(F.linear(inputs[0].float(), self.lora_down[key]), self.lora_up[key])
            return output + delta.to(output.dtype)
        return hook

    @torch.no_grad()
    def svd_residuals(self, model, base_model) -> dict[str, tuple[torch.Tensor, ...]]:
        """Full SVD of (original layer weight - merged weight) for every pass and linear."""
        factors = {}
        for index, originals in self.groups.items():
            merged = dict(model.model.layers[index].named_modules())
            for pass_index, original_index in enumerate(originals):
                for name, module in base_model.model.layers[original_index].named_modules():
                    if not isinstance(module, nn.Linear):
                        continue
                    residual = module.weight.float() - merged[name].weight.float().to(module.weight.device)
                    try:
                        u, s, vh = torch.linalg.svd(residual, full_matrices=False)
                    except RuntimeError:
                        u, s, vh = torch.linalg.svd(residual.cpu(), full_matrices=False)
                    factors[_key(index, pass_index, name)] = (u, s, vh)
        return factors

    @torch.no_grad()
    def load_svd(self, factors: dict[str, tuple[torch.Tensor, ...]]) -> None:
        for key, (u, s, vh) in factors.items():
            rank = self.lora_down[key].shape[0]
            root = s[:rank].sqrt()
            self.lora_up[key].copy_((u[:, :rank] * root).to(self.lora_up[key]))
            self.lora_down[key].copy_((root[:, None] * vh[:rank]).to(self.lora_down[key]))

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        return {"gate_step": [*self.gate.values(), *self.step.values()],
                "lora": [*self.lora_down.values(), *self.lora_up.values()]}


class LoopPass(nn.Module):
    """One execution of a shared layer with that pass's gate, embedding and LoRA."""

    def __init__(self, layer: nn.Module, adapters: LoopAdapters, index: int, pass_index: int):
        super().__init__()
        self.layer = layer
        self._adapters = [adapters]  # not registered here: the model owns the adapters
        self.index, self.pass_index = index, pass_index

    def forward(self, hidden_states, *args, **kwargs):
        adapters = self._adapters[0]
        key = str(self.index)
        x = hidden_states
        if key in adapters.step:
            x = x + adapters.step[key][self.pass_index].to(x.dtype)
        adapters.active = (self.index, self.pass_index)
        try:
            outputs = self.layer(x, *args, **kwargs)
        finally:
            adapters.active = None
        new = outputs[0]
        if key in adapters.gate:
            gate = adapters.gate[key][self.pass_index]
            new = (hidden_states.float() + gate * (new.float() - hidden_states.float())).to(new.dtype)
        return (new, *outputs[1:])


def adapter_layers(model, mapping: list[Any], adapters: LoopAdapters) -> list[nn.Module]:
    """Merge-aware logical schedule whose repeated layers go through LoopPass."""
    layers: list[nn.Module] = []
    for index, item in enumerate(mapping):
        layer = model.model.layers[index]
        if index in adapters.groups:
            layers.extend(LoopPass(layer, adapters, index, p)
                          for p in range(len(adapters.groups[index])))
        else:
            layers.append(layer)
    return layers
