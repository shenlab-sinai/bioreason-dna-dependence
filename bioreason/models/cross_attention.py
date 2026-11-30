"""Gated cross-attention adapter for genomic-embedding fusion (dna_fusion_mode="cross_attention";
not used in the paper).

Instead of placing DNA
embeddings directly into the LLM's input prefix (the existing "concat"/"delta"
`dna_fusion_mode`s in dna_llm.py) and leaving it to ordinary self-attention to
pull useful signal out of them, a handful of the LLM's decoder layers are
wrapped so their hidden states can additionally cross-attend into an external
"allele-aware" genomic memory (reference / alternate / delta embeddings from
the frozen DNA encoder). A learned sigmoid gate scales the cross-attention
contribution before it's added back as a residual, so the adapter can start
near-identity and only pull in genomic context where it actually helps
(Flamingo-style design, arXiv 2204.14198).
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedGenomicCrossAttention(nn.Module):
    """One gated cross-attention block: LLM hidden states query a genomic memory.

    Implemented with manual (not nn.MultiheadAttention) projections, deliberately
    named `xattn_*` rather than the conventional `q_proj`/`k_proj`/`v_proj`/`out_proj`.
    Those conventional names are exactly what `get_target_modules()` in dna_llm.py
    scans for to build the LoRA `target_modules` list for the *base* LLM -- reusing
    them here (or nn.MultiheadAttention, whose internal output projection is
    hardcoded as `out_proj`) would make PEFT silently LoRA-wrap pieces of this brand
    new, never-pretrained module too, on top of the explicit full-finetune unfreezing
    `DNALLMModel.unfreeze_cross_attention()` already does for it.
    """

    def __init__(self, d_llm: int, n_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        if d_llm % n_heads != 0:
            raise ValueError(f"d_llm ({d_llm}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.head_dim = d_llm // n_heads

        self.xattn_q = nn.Linear(d_llm, d_llm, bias=False)
        self.xattn_k = nn.Linear(d_llm, d_llm, bias=False)
        self.xattn_v = nn.Linear(d_llm, d_llm, bias=False)
        self.xattn_o = nn.Linear(d_llm, d_llm, bias=False)
        self.dropout_p = dropout

        self.xattn_gate = nn.Linear(d_llm, d_llm)
        self.norm = nn.LayerNorm(d_llm)
        # Zero-init so the adapter starts as a near no-op (gate ~ sigmoid(-4) ~ 0.018)
        # instead of injecting an untrained, potentially large cross-attn signal into
        # a mostly-frozen/LoRA'd LLM from step 0.
        nn.init.zeros_(self.xattn_gate.weight)
        nn.init.constant_(self.xattn_gate.bias, -4.0)
        nn.init.zeros_(self.xattn_o.weight)

    def forward(
        self,
        h_text: torch.Tensor,
        z_genomic: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            h_text: [batch, text_len, d_llm] -- the decoder layer's hidden states so far.
            z_genomic: [batch, mem_len, d_llm] -- projected ref/alt/delta genomic memory.
            key_padding_mask: [batch, mem_len] bool, True at positions to ignore (padding).
        """
        if z_genomic.shape[1] == 0:
            return h_text

        B, Tq, D = h_text.shape
        Tk = z_genomic.shape[1]
        h_norm = self.norm(h_text)

        q = self.xattn_q(h_norm).view(B, Tq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.xattn_k(z_genomic).view(B, Tk, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.xattn_v(z_genomic).view(B, Tk, self.n_heads, self.head_dim).transpose(1, 2)

        attn_mask = None
        if key_padding_mask is not None:
            # scaled_dot_product_attention's bool mask convention is True=attend, the
            # opposite of key_padding_mask's True=pad -- invert, and broadcast over
            # the head and query-length dims: [batch, 1, 1, mem_len].
            attn_mask = ~key_padding_mask[:, None, None, :]

        ctx = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        ctx = ctx.transpose(1, 2).contiguous().view(B, Tq, D)
        ctx = self.xattn_o(ctx)

        g = torch.sigmoid(self.xattn_gate(h_norm))
        return h_text + g * ctx


class CrossAttentionDecoderLayer(nn.Module):
    """Wraps one frozen/LoRA'd HF decoder layer with a GatedGenomicCrossAttention
    adapter applied after the layer's own self-attention + MLP sublayers.

    The genomic memory for the current forward pass isn't part of the standard HF
    decoder-layer call signature (input_ids/hidden_states/attention_mask/...), so it
    can't be threaded through `Qwen3ForCausalLM.forward()`'s normal kwargs without
    forking HF code. Instead it's pushed into every wrapped layer via `set_memory()`
    right before the surrounding `DNALLMModel` invokes `self.text_model(...)` (see
    `DNALLMModel._set_cross_attn_memory`), then read back here on each call. This
    also transparently covers autoregressive generation: `text_model.generate()`
    re-invokes each decoder layer's forward once per new token via HF's internal KV-
    cache loop, but never routes back through `DNALLMModel.forward()` -- the memory
    set once before `generate()` starts persists across all of those calls unchanged.
    """

    def __init__(self, inner_layer: nn.Module, cross_attn: GatedGenomicCrossAttention):
        super().__init__()
        self.inner_layer = inner_layer
        self.cross_attn = cross_attn
        self._memory: Optional[torch.Tensor] = None
        self._memory_mask: Optional[torch.Tensor] = None

    def __getattr__(self, name: str):
        # nn.Module.__getattr__ (checked first, via super()) only resolves
        # parameters/buffers/submodules -- it doesn't know about the wrapped HF decoder
        # layer's own plain attributes. Some HF model code reads those directly off each
        # layer, e.g. Qwen3Model.forward() reads `decoder_layer.attention_type` to route
        # sliding-window vs full attention, so fall back to the wrapped layer.
        try:
            return super().__getattr__(name)
        except AttributeError:
            modules = self.__dict__.get("_modules", {})
            inner_layer = modules.get("inner_layer")
            if inner_layer is not None and hasattr(inner_layer, name):
                return getattr(inner_layer, name)
            raise

    def set_memory(
        self,
        memory: Optional[torch.Tensor],
        memory_key_padding_mask: Optional[torch.Tensor],
    ) -> None:
        self._memory = memory
        self._memory_mask = memory_key_padding_mask

    def forward(self, hidden_states, *args, **kwargs):
        outputs = self.inner_layer(hidden_states, *args, **kwargs)
        is_tuple = isinstance(outputs, tuple)
        new_hidden = outputs[0] if is_tuple else outputs

        if self._memory is not None:
            mem = self._memory.to(dtype=new_hidden.dtype, device=new_hidden.device)
            mask = self._memory_mask
            if mask is not None:
                mask = mask.to(device=new_hidden.device)
            new_hidden = self.cross_attn(new_hidden, mem, key_padding_mask=mask)

        if is_tuple:
            return (new_hidden,) + outputs[1:]
        return new_hidden
