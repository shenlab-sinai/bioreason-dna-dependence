"""Compatibility layer for running this repository's evaluation code on the released BioReason (Evo 2)
checkpoints (mims-harvard/bio-posttrain-qwen3-1.7b-dna-sft and -rl). Import before constructing DNALLMModel.

Their dna_projection.pt holds the projection only (no norm.* keys), while DNALLMModel applies a
post-projection LayerNorm; that LayerNorm becomes Identity when the checkpoint has no norm keys.
Evo 2 runs from evo2 0.6.0 + vtx 1.1.0 with the PyTorch linear and attention fallbacks (equivalent to
BIOREASON_USE_VORTEX_PYTORCH_LINEAR=1), without transformer_engine or flash_attn.
"""
import os

import torch
from torch import nn

from bioreason.models.dna_vllm import DNALLMModel

_orig_load = DNALLMModel.load_custom_components


def _load_custom_components(self, llm_dir):
    _orig_load(self, llm_dir)
    state = torch.load(os.path.join(llm_dir, "dna_projection.pt"), map_location="cpu", weights_only=True)
    if not any(k.startswith("norm.") for k in state):
        self.dna_proj_norm = nn.Identity()
        print("[evo2_compat] dna_projection.pt has no norm.* keys -> dna_proj_norm = Identity", flush=True)


DNALLMModel.load_custom_components = _load_custom_components


# Patch 2: Evo2 left-pads and is causal, but DNALLMModel's concat path keeps projected[seq, :valid_len] of a
# left-padded batch, so any padded sequence (indels; mixed-length batches) would get pad-position embeddings,
# and the pads would also leak into real positions through causal attention. Encode each sequence alone on its
# unpadded ids (as the released checkpoints' own evaluation code does: one sequence per tokenizer call), then project.
_orig_process = DNALLMModel.process_dna_embeddings


@torch.no_grad()
def _process_dna_embeddings(self, dna_tokenized, batch_idx_map, batch_size):
    if not (getattr(self, "dna_is_evo2", False) and getattr(self, "dna_fusion_mode", "concat") == "concat"):
        return _orig_process(self, dna_tokenized, batch_idx_map, batch_size)
    dev = next(self.dna_model.model.parameters()).device
    pdev, pdt = self.dna_projection.weight.device, self.dna_projection.weight.dtype
    per_batch = [[] for _ in range(batch_size)]
    for seq_idx, b_idx in enumerate(batch_idx_map):
        mask = dna_tokenized["attention_mask"][seq_idx].bool()
        ids = dna_tokenized["input_ids"][seq_idx][mask.to(dna_tokenized["input_ids"].device)][None].to(dev)
        _, emb = self.dna_model(ids, return_embeddings=True, layer_names=[self.dna_embedding_layer])
        h = emb[self.dna_embedding_layer].squeeze(0).to(device=pdev, dtype=pdt)
        per_batch[b_idx].append(self.dna_proj_norm(self.dna_projection(h)))
    return [torch.cat(x, 0) if x else torch.zeros((0, self.text_hidden_size), device=pdev, dtype=pdt)
            for x in per_batch]


DNALLMModel.process_dna_embeddings = _process_dna_embeddings
