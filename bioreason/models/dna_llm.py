import os
from argparse import ArgumentParser
import torch
import torch.nn as nn
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
)

from typing import Optional, List, Dict, Any, Union, Tuple

from bioreason.models.dl.processing_dl import DLProcessor
from bioreason.models.dl.chat_template_dl import CHAT_TEMPLATE
from bioreason.models.evo2_tokenizer import Evo2Tokenizer, register_evo2_tokenizer
from bioreason.models.cross_attention import GatedGenomicCrossAttention, CrossAttentionDecoderLayer

register_evo2_tokenizer()

def get_target_modules(model):
    # Apply LoRA to all linear layers in the text model
    target_modules = []

    # Get all unique linear layer names
    seen_names = set()
    for name, module in model.text_model.named_modules():
        # Skip the gated cross-attention adapters (dna_fusion_mode="cross_attention",
        # see CrossAttentionDecoderLayer in bioreason/models/cross_attention.py) --
        # those are new, never-pretrained modules that DNALLMModel.unfreeze_cross_attention()
        # already fully unfreezes for training; they shouldn't be discovered here and
        # partially LoRA-wrapped on top of that.
        if ".cross_attn." in name or name.endswith(".cross_attn"):
            continue
        if isinstance(module, torch.nn.Linear):
            names = name.split(".")
            target_name = names[-1]  # Use the last part of the name

            # Skip output head but include all other linear layers
            if target_name != "lm_head" and target_name not in seen_names:
                target_modules.append(target_name)
                seen_names.add(target_name)

    # Add attention-specific layers
    attention_patterns = [
        "q_proj",
        "k_proj",
        "v_proj",
        "out_proj",
        "query",
        "key",
        "value",
    ]
    for pattern in attention_patterns:
        if pattern not in seen_names:
            target_modules.append(pattern)

    # Return all unique layer names to apply LoRA to all layers
    return list(target_modules)


class DNALLMModel(nn.Module):
    """
    A combined model that processes both DNA sequences and text inputs.

    The model uses a DNA encoder (like NucleotideTransformer) to extract features from DNA sequences
    and a text model (LLM) to process text inputs and generate responses. The DNA features are
    projected to the text model's embedding space and prepended to the text embeddings.
    """

    def __init__(
        self,
        text_model_name: str,
        dna_model_name: str,
        cache_dir: Optional[str] = None,
        max_length_dna: int = 2048,
        max_length_text: int = 512,
        text_model_finetune: bool = True,
        dna_model_finetune: bool = True,
        dna_is_evo2: bool = False,
        dna_embedding_layer: str = None,
        device: str = "cuda",
        dna_fusion_mode: str = "concat",
        cross_attn_every_n_layers: int = 4,
        cross_attn_heads: int = 8,
        dna_reinject_len: int = 0,
        ablate_dna: str = "none",
    ):
        """
        Initialize the DNALLMModel.

        Args:
            text_model_name: Name of the text model to be used.
            dna_model_name: Name of the DNA model to be used.
            cache_dir: Directory to cache the models.
            max_length_dna: Maximum length of DNA sequences. Defaults to 2048.
            max_length_text: Maximum length of text sequences. Defaults to 512.
            text_model_finetune: Whether to finetune the text model. Defaults to True.
            dna_model_finetune: Whether to finetune the DNA model. Defaults to True.
            dna_is_evo2: Whether the DNA model is Evo2. Defaults to False.
            dna_embedding_layer: Name of the layer to use for the Evo2 model. Defaults to None.
            dna_fusion_mode: "concat" (default; the two-part DNA input) injects the
                reference and variant DNA embeddings back to back, leaving it to the
                LLM's attention to infer the ref/alt difference from two long, mostly
                identical sequences. "delta" replaces the variant block with an explicit
                per-token difference (variant_raw - reference_raw), computed in DNA-encoder
                space before projection, then projected through the same dna_projection/
                dna_proj_norm layers -- so the LLM receives [reference block, delta block]
                instead of [reference block, variant block]. Requires dna_sequences to be
                ordered in (reference, variant) pairs (optionally repeated, e.g. with a
                local-window pair appended) -- see format_variant_effect_for_dna_llm.
                Making the ref/alt difference explicit removes the burden of inferring it
                from two near-duplicate sequences via self-attention alone.
                "delta_full" (the three-part DNA input of the paper) does NOT drop the alt block:
                the LLM receives [reference block, alt block, delta block] (three
                projected blocks per ref/alt pair, alt kept verbatim rather than replaced)
                instead of "delta" mode's [reference block, delta block] (two blocks, alt
                discarded once the difference is computed). Same input pair ordering
                requirement as "delta".
                "cross_attention" (not used in the paper): instead of
                writing any real DNA content into the LLM's input prefix at all, a
                separate ref/alt/delta memory is built from the frozen DNA encoder's raw
                hidden states (see build_genomic_memory) and a handful of the LLM's
                decoder layers are wrapped with a GatedGenomicCrossAttention adapter
                (bioreason/models/cross_attention.py) so the LLM can attend into that
                memory directly, gated per-token, instead of relying on self-attention
                over injected prefix tokens. The <|dna_pad|> tokens still appear in the
                prompt (dataset formatting is unchanged) but in this mode they receive
                the text model's ordinary (frozen, untouched-by-LoRA) embedding-table
                row for that token id -- a fixed placeholder, not real DNA content.
            cross_attn_every_n_layers: only used when dna_fusion_mode="cross_attention".
                Insert one adapter every N decoder layers (e.g. 4 -> layers 3, 7, 11, ...
                0-indexed).
            cross_attn_heads: only used when dna_fusion_mode="cross_attention". Number
                of attention heads in each GatedGenomicCrossAttention adapter.
            dna_reinject_len: 0 (default, disabled; used for every model in the paper)
                or a positive int K. When > 0, registers a
                second special token, <|dna_summary_pad|>, and reserves K copies
                of it (inserted by the chat template right after </think>, before
                the answer text) to be filled at the embedding level with a
                K-chunk mean-pooled summary of the same per-example DNA embedding
                already computed for the prefix injection -- giving the answer
                token short-range access to real DNA content regardless of how
                long the reasoning chain preceding it is. Not supported for
                dna_fusion_mode="cross_attention" (raises ValueError).
            ablate_dna: "none" (default), "zero" or "shuffle"; only used with
                dna_fusion_mode="cross_attention" (the prefix-injection modes are perturbed
                in bioreason/models/dna_vllm.py instead). "zero" replaces every valid
                (non-padded) memory slot with zeros; "shuffle" permutes the valid slots
                within each example. The memory is set once per generation, so the
                perturbation applies to the whole generated text.
        """
        super().__init__()

        if dna_fusion_mode not in ("concat", "delta", "delta_full", "cross_attention"):
            raise ValueError(
                f"dna_fusion_mode must be 'concat', 'delta', 'delta_full', or 'cross_attention', got {dna_fusion_mode!r}"
            )
        if ablate_dna not in ("none", "zero", "shuffle"):
            raise ValueError(f"ablate_dna must be 'none', 'zero', or 'shuffle', got {ablate_dna!r}")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.text_model_finetune = text_model_finetune
        self.dna_model_finetune = dna_model_finetune
        self.max_length_dna = max_length_dna
        self.max_length_text = max_length_text
        self.dna_is_evo2 = dna_is_evo2
        self.dna_embedding_layer = dna_embedding_layer
        self.dna_fusion_mode = dna_fusion_mode
        self.cross_attn_every_n_layers = cross_attn_every_n_layers
        self.cross_attn_heads = cross_attn_heads
        self.ablate_dna = ablate_dna
        # Populated below, only when dna_fusion_mode == "cross_attention". Deliberately a
        # plain python list, not an nn.ModuleList: the GatedGenomicCrossAttention modules
        # are already registered exactly once, as submodules of the wrapped decoder layers
        # inside self.text_model -- this list just gives cheap access to those same live
        # objects (for set_memory()/unfreezing) without a second nn.Module registration
        # path that could complicate parameter/state_dict deduplication.
        self._cross_attn_wrapped_layers: List[CrossAttentionDecoderLayer] = []


        # Load the text model and tokenizer
        self.text_model = AutoModelForCausalLM.from_pretrained(
            text_model_name,
            cache_dir=cache_dir,
            trust_remote_code=True,
            device_map=device
        )
        self.text_tokenizer = AutoTokenizer.from_pretrained(
            text_model_name,
            trust_remote_code=True
        )
        self.text_config = self.text_model.config
        self.text_tokenizer.chat_template = CHAT_TEMPLATE
        self.text_tokenizer.pad_token = self.text_tokenizer.eos_token

        new_tokens = ["<|dna_start|>", "<|dna_pad|>", "<|dna_end|>", "<|dna_summary_pad|>"]
        self.text_tokenizer.add_special_tokens({"additional_special_tokens": new_tokens})
        self.text_model.resize_token_embeddings(len(self.text_tokenizer))
        self.dna_token_id = self.text_tokenizer.convert_tokens_to_ids("<|dna_pad|>")
        self.dna_summary_token_id = self.text_tokenizer.convert_tokens_to_ids("<|dna_summary_pad|>")

        self.dna_reinject_len = dna_reinject_len
        if dna_reinject_len > 0 and dna_fusion_mode == "cross_attention":
            raise ValueError(
                "dna_reinject_len > 0 is not supported for dna_fusion_mode='cross_attention' "
                "(no prefix embedding exists to pool from in that mode)."
            )


        # Load the DNA model and tokenizer
        if not self.dna_is_evo2:
            self.dna_model = AutoModelForMaskedLM.from_pretrained(
                dna_model_name, cache_dir=cache_dir, trust_remote_code=True
            )
            self.dna_tokenizer = AutoTokenizer.from_pretrained(dna_model_name, trust_remote_code=True)
            self.dna_config = self.dna_model.config

        else:
            from evo2 import Evo2
            # Vortex shards across all GPUs via torch.cuda.device_count().
            # Restrict to 1 so the frozen encoder stays on cuda:0 per rank
            # instead of spreading across all visible devices and conflicting
            # with sibling DeepSpeed ranks in shared GPU mode.
            _real_device_count = torch.cuda.device_count
            torch.cuda.device_count = lambda: 1
            try:
                self.dna_model = Evo2(dna_model_name)
            finally:
                torch.cuda.device_count = _real_device_count
            # TE 2.16.0 FP8 GEMMs corrupt the cuBLAS-LT context on non-Hopper GPUs
            # (L40S / Ada CC 8.9). Disable FP8 on all TELinear layers post-load;
            # weights are already BF16 so the non-FP8 path is a straight BF16 GEMM.
            try:
                import vortex.model.layers as _vl
                for _m in self.dna_model.model.modules():
                    if isinstance(_m, _vl.TELinear):
                        _m.use_fp8_input_projections = False
            except Exception:
                pass
            self.dna_tokenizer = Evo2Tokenizer(self.dna_model.tokenizer)
            self.dna_config = self.dna_model.model.config

        # Get model dimensions
        self.text_hidden_size = self.text_config.hidden_size
        self.dna_hidden_size = self.dna_config.hidden_size

        # Create projection layer to map DNA embeddings to text model's embedding space
        self.dna_projection = nn.Linear(self.dna_hidden_size, self.text_hidden_size)
        # Normalize projected embeddings before LLM injection.
        # Evo2 block-layer outputs (e.g. blocks.20.mlp.l3) can have very large magnitudes;
        # without this, the random-init projection produces embeddings that overflow BF16
        # attention, causing NaN loss from the first step at the original BioReason settings
        # (learning rate 5e-5, LoRA alpha 64).
        self.dna_proj_norm = nn.LayerNorm(self.text_hidden_size)

        if self.dna_fusion_mode == "cross_attention":
            # Type embeddings tag each memory slot as reference/alt/delta before the
            # shared projection -- analogous to "delta" mode's ref/alt subtraction, but
            # keeping all three streams available to the LLM (as separate memory slots
            # it can selectively attend to) instead of collapsing to two blocks.
            self.genomic_type_embedding = nn.Embedding(3, self.dna_hidden_size)
            self._install_cross_attention_layers()

        # Create processor for handling inputs
        self.processor = DLProcessor(tokenizer=self.text_tokenizer, dna_tokenizer=self.dna_tokenizer)

    def _get_decoder_layers(self) -> nn.ModuleList:
        """Locates the HF causal-LM's decoder layer ModuleList (e.g. Qwen3ForCausalLM's
        `.model.layers`) so cross-attention adapters can be spliced into it in place."""
        base = self.text_model
        for attr in ("model", "transformer", "gpt_neox"):
            if hasattr(base, attr):
                base = getattr(base, attr)
                break
        if not hasattr(base, "layers"):
            raise AttributeError(
                "Could not locate a decoder layer list on text_model for cross-attention "
                "insertion (tried .model.layers / .transformer.layers / .gpt_neox.layers)."
            )
        return base.layers

    def _install_cross_attention_layers(self) -> None:
        """Wraps every `cross_attn_every_n_layers`-th decoder layer in place with a
        GatedGenomicCrossAttention adapter (see bioreason/models/cross_attention.py).
        Must run before any LoRA wrapping (train_dna_qwen.py's get_peft_model call) so
        LoRA's target-module discovery still finds the inner attention/MLP linears of
        the wrapped layers (it matches on each module's last dotted-name component,
        which is unaffected by the extra `.inner_layer.` in the path)."""
        layers = self._get_decoder_layers()
        n_installed = 0
        for i in range(len(layers)):
            if i % self.cross_attn_every_n_layers != self.cross_attn_every_n_layers - 1:
                continue
            cross_attn = GatedGenomicCrossAttention(self.text_hidden_size, n_heads=self.cross_attn_heads)
            wrapped = CrossAttentionDecoderLayer(layers[i], cross_attn)
            layers[i] = wrapped
            self._cross_attn_wrapped_layers.append(wrapped)
            n_installed += 1
        print(
            f"[cross_attention] Installed {n_installed} gated cross-attention adapters "
            f"every {self.cross_attn_every_n_layers} layers ({len(layers)} decoder layers total)."
        )

    def unfreeze_cross_attention(self) -> None:
        """Cross-attention adapters live inside text_model's own module tree, so if
        text_model later gets LoRA-wrapped (peft.get_peft_model), peft's
        _mark_only_adapters_as_trainable step will freeze them along with the rest of
        the base LLM. Call this AFTER that wrapping to re-enable them -- mirrors how
        dna_projection (which lives outside text_model and is never touched by peft)
        is unconditionally kept trainable. No-op when dna_fusion_mode != "cross_attention"."""
        for wrapped in self._cross_attn_wrapped_layers:
            for param in wrapped.cross_attn.parameters():
                param.requires_grad = True
        if hasattr(self, "genomic_type_embedding"):
            for param in self.genomic_type_embedding.parameters():
                param.requires_grad = True

    def _set_cross_attn_memory(
        self,
        memory: Optional[torch.Tensor],
        key_padding_mask: Optional[torch.Tensor],
    ) -> None:
        for wrapped in self._cross_attn_wrapped_layers:
            wrapped.set_memory(memory, key_padding_mask)

    def build_genomic_memory(
        self,
        dna_tokenized: Dict[str, torch.Tensor],
        batch_idx_map: List[int],
        batch_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Builds the padded "allele-aware external memory"
        for dna_fusion_mode="cross_attention": [reference, alt, delta] embedding blocks
        per (reference, variant) sequence pair, tagged with a learned type embedding in
        DNA-encoder space (before projection) and projected through the shared
        dna_projection/dna_proj_norm layers, same as "delta" mode's math.

        Unlike process_dna_embeddings' ragged per-example list (used by "concat"/"delta",
        which get concatenated directly into a single flattened prefix), this returns a
        single zero-padded [batch, mem_len, d_llm] tensor plus a key_padding_mask (True =
        padding), because nn.MultiheadAttention requires a fixed-size batched memory.

        Returns:
            memory: [batch_size, max_mem_len, text_hidden_size]
            key_padding_mask: [batch_size, max_mem_len] bool, True at padded positions
        """
        if self.dna_is_evo2:
            dna_device = next(self.dna_model.model.parameters()).device
        else:
            dna_device = next(self.dna_model.parameters()).device

        dna_tokenized = {
            k: v.to(dna_device) if isinstance(v, torch.Tensor) else v
            for k, v in dna_tokenized.items()
        }

        with torch.no_grad():
            if self.dna_is_evo2:
                embedding_layer = self.dna_embedding_layer if self.dna_embedding_layer is not None else "norm"
                hidden_states_list = []
                for seq_idx in range(len(dna_tokenized["input_ids"])):
                    input_ids = dna_tokenized["input_ids"][seq_idx : seq_idx + 1]
                    _, embeddings = self.dna_model(
                        input_ids, return_embeddings=True, layer_names=[embedding_layer]
                    )
                    hidden_states_list.append(embeddings[embedding_layer].squeeze(0))
                if not hidden_states_list:
                    empty = torch.zeros(
                        (batch_size, 0, self.text_hidden_size),
                        device=self.dna_projection.weight.device,
                        dtype=self.dna_projection.weight.dtype,
                    )
                    empty_mask = torch.zeros((batch_size, 0), dtype=torch.bool, device=empty.device)
                    return empty, empty_mask
                hidden_states = torch.stack(hidden_states_list)
            else:
                outputs = self.dna_model(
                    input_ids=dna_tokenized["input_ids"],
                    attention_mask=dna_tokenized["attention_mask"],
                    output_hidden_states=True,
                )
                hidden_states = outputs.hidden_states[-1]

        hidden_states = hidden_states.to(device=self.dna_projection.weight.device, dtype=self.dna_projection.weight.dtype)

        raw_by_batch: List[List[torch.Tensor]] = [[] for _ in range(batch_size)]
        for seq_idx, batch_idx in enumerate(batch_idx_map):
            mask = dna_tokenized["attention_mask"][seq_idx].to(hidden_states.device).bool()
            raw_by_batch[batch_idx].append(hidden_states[seq_idx][mask])

        type_emb = self.genomic_type_embedding.weight.to(hidden_states.device, hidden_states.dtype)
        ref_type, alt_type, delta_type = type_emb[0], type_emb[1], type_emb[2]

        def _project(x: torch.Tensor) -> torch.Tensor:
            return self.dna_proj_norm(self.dna_projection(x))

        per_example_blocks: List[torch.Tensor] = []
        for seqs in raw_by_batch:
            if not seqs:
                per_example_blocks.append(
                    torch.zeros((0, self.text_hidden_size),
                                device=self.dna_projection.weight.device,
                                dtype=self.dna_projection.weight.dtype)
                )
                continue
            if len(seqs) % 2 != 0:
                raise ValueError(
                    f"dna_fusion_mode='cross_attention' expects DNA sequences in (reference, "
                    f"variant) pairs, got an odd count ({len(seqs)}) for one example."
                )
            blocks = []
            for pair_idx in range(0, len(seqs), 2):
                ref_raw, alt_raw = seqs[pair_idx], seqs[pair_idx + 1]
                n = min(ref_raw.shape[0], alt_raw.shape[0])
                if ref_raw.shape[0] != alt_raw.shape[0]:
                    print(f"[dna_fusion_mode=cross_attention] WARNING: ref/alt token count "
                          f"mismatch ({ref_raw.shape[0]} vs {alt_raw.shape[0]}); truncating to {n}.")
                ref_raw, alt_raw = ref_raw[:n], alt_raw[:n]
                delta_raw = alt_raw - ref_raw
                blocks.append(_project(ref_raw + ref_type))
                blocks.append(_project(alt_raw + alt_type))
                blocks.append(_project(delta_raw + delta_type))
            per_example_blocks.append(torch.cat(blocks, dim=0))

        max_len = max((b.shape[0] for b in per_example_blocks), default=0)
        memory = torch.zeros(
            (batch_size, max_len, self.text_hidden_size),
            device=self.dna_projection.weight.device,
            dtype=self.dna_projection.weight.dtype,
        )
        key_padding_mask = torch.ones((batch_size, max_len), dtype=torch.bool, device=memory.device)
        for i, block in enumerate(per_example_blocks):
            L = block.shape[0]
            if L > 0:
                memory[i, :L] = block
                key_padding_mask[i, :L] = False

        return memory, key_padding_mask

    def _apply_dna_ablation(
        self,
        memory: torch.Tensor,
        key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply ablate_dna to the cross-attention memory ("none" is a no-op). Works per row, so
        padded slots (key_padding_mask=True) are never mixed with real content."""
        if self.ablate_dna == "none":
            return memory
        memory = memory.clone()
        for i in range(memory.shape[0]):
            valid = ~key_padding_mask[i]
            n_valid = int(valid.sum().item())
            if n_valid == 0:
                continue
            if self.ablate_dna == "zero":
                memory[i, valid] = 0.0
            elif self.ablate_dna == "shuffle":
                idx = torch.randperm(n_valid, device=memory.device)
                memory[i, valid] = memory[i, valid][idx]
        return memory

    def _resolve_dna_context(
        self,
        dna_tokenized: Optional[Dict[str, torch.Tensor]],
        batch_idx_map: Optional[List[int]],
        batch_size: int,
    ) -> Optional[List[torch.Tensor]]:
        """Shared by forward()/get_prompt_embeddings(). In "cross_attention" mode, sets
        (or clears) the external memory on every wrapped decoder layer and returns None
        (no prefix injection). In the prefix modes, returns the ragged per-example
        embedding list for prefix injection."""
        if self.dna_fusion_mode == "cross_attention":
            if dna_tokenized is not None and batch_idx_map:
                memory, mem_mask = self.build_genomic_memory(dna_tokenized, batch_idx_map, batch_size)
                memory = self._apply_dna_ablation(memory, mem_mask)
            else:
                memory, mem_mask = None, None
            self._set_cross_attn_memory(memory, mem_mask)
            return None

        if dna_tokenized is not None and batch_idx_map:
            return self.process_dna_embeddings(dna_tokenized, batch_idx_map, batch_size)
        return None

    def get_dna_embeds(
        self,
        dna_tokenized: Optional[Dict[str, torch.Tensor]],
        batch_idx_map: Optional[List[int]],
        batch_size: int,
    ) -> Optional[List[torch.Tensor]]:
        """Projected per-example DNA embedding blocks, computed outside a forward() call (used by
        the optional contrastive DNA loss in train_dna_qwen.py). Returns None for
        dna_fusion_mode="cross_attention", which has no embedding prefix."""
        if self.dna_fusion_mode == "cross_attention":
            return None
        return self._resolve_dna_context(dna_tokenized, batch_idx_map, batch_size)

    def process_dna_embeddings(
        self,
        dna_tokenized: Dict[str, torch.Tensor],
        batch_idx_map: List[int],
        batch_size: int,
    ) -> List[torch.Tensor]:
        """
        Process DNA sequences to obtain embeddings.

        Args:
            dna_tokenized: Tokenized DNA sequences
            batch_idx_map: Mapping of each sequence to its batch item
            batch_size: Number of items in the batch

        Returns:
            List of tensor embeddings for each batch item
        """
        # Get the device of the DNA model
        # Handle Evo2 wrapper vs HuggingFace models
        if self.dna_is_evo2:
            dna_device = next(self.dna_model.model.parameters()).device
        else:
            dna_device = next(self.dna_model.parameters()).device
        
        # Move DNA tokenized inputs to the same device as the DNA model
        dna_tokenized = {
            k: v.to(dna_device) if isinstance(v, torch.Tensor) else v
            for k, v in dna_tokenized.items()
        }
        
        # Process all sequences to get DNA representations
        with torch.no_grad():
            # Handle different model types based on dna_is_evo2 attribute
            if self.dna_is_evo2:  # Evo2 model (never accepts attention_mask)
                # Default to final norm layer when no specific layer requested
                embedding_layer = self.dna_embedding_layer if self.dna_embedding_layer is not None else "norm"
                hidden_states_list = []

                for seq_idx in range(len(dna_tokenized["input_ids"])):
                    # Extract single sequence
                    input_ids = dna_tokenized["input_ids"][seq_idx:seq_idx+1]

                    # Call Evo2 with return_embeddings=True
                    _, embeddings = self.dna_model(
                        input_ids,
                        return_embeddings=True,
                        layer_names=[embedding_layer]
                    )

                    # Get embeddings for the specified layer
                    seq_embeddings = embeddings[embedding_layer].squeeze(0)
                    hidden_states_list.append(seq_embeddings)
                
                # Stack to get same format as non-Evo2 output
                if hidden_states_list:
                    hidden_states = torch.stack(hidden_states_list)
                else:
                    # Return empty tensors on the correct device, one per batch item
                    return [torch.zeros((0, self.text_hidden_size),
                                       device=self.dna_projection.weight.device,
                                       dtype=self.dna_projection.weight.dtype)
                           for _ in range(batch_size)]
                    
            else:  # Standard HuggingFace model
                # Use existing code path for HF models
                outputs = self.dna_model(
                    input_ids=dna_tokenized["input_ids"],
                    attention_mask=dna_tokenized["attention_mask"],
                    output_hidden_states=True,
                )
                # Get the last hidden state
                hidden_states = outputs.hidden_states[-1]  # shape: [n_seqs, seq_len, hidden_dim]

        hidden_states = hidden_states.to(device=self.dna_projection.weight.device, dtype=self.dna_projection.weight.dtype)

        def _project(x: torch.Tensor) -> torch.Tensor:
            return self.dna_proj_norm(self.dna_projection(x))

        if self.dna_fusion_mode in ("delta", "delta_full"):
            # Group RAW (unprojected) per-sequence embeddings by batch item first, using
            # the attention mask to drop padding (Evo2 left-pads, HF DNA tokenizers
            # right-pad — mask-indexing handles both), so ref/alt subtraction happens in
            # DNA-encoder space before the shared projection.
            raw_by_batch: List[List[torch.Tensor]] = [[] for _ in range(batch_size)]
            for seq_idx, batch_idx in enumerate(batch_idx_map):
                mask = dna_tokenized["attention_mask"][seq_idx].to(hidden_states.device).bool()
                raw_by_batch[batch_idx].append(hidden_states[seq_idx][mask])

            result = []
            for seqs in raw_by_batch:
                if not seqs:
                    result.append(torch.zeros((0, self.text_hidden_size),
                                               device=self.dna_projection.weight.device,
                                               dtype=self.dna_projection.weight.dtype))
                    continue
                if len(seqs) % 2 != 0:
                    raise ValueError(
                        f"dna_fusion_mode={self.dna_fusion_mode!r} expects DNA sequences in "
                        f"(reference, variant) pairs, got an odd count ({len(seqs)}) for one example."
                    )
                blocks = []
                for pair_idx in range(0, len(seqs), 2):
                    ref_raw, alt_raw = seqs[pair_idx], seqs[pair_idx + 1]
                    n = min(ref_raw.shape[0], alt_raw.shape[0])
                    if ref_raw.shape[0] != alt_raw.shape[0]:
                        print(f"[dna_fusion_mode={self.dna_fusion_mode}] ref/alt token count mismatch "
                              f"({ref_raw.shape[0]} vs {alt_raw.shape[0]}); the difference block is zero "
                              f"past position {n}.")
                    # The variant and difference blocks span the variant's full token count, matching the
                    # <|dna_pad|> tokens the processor reserves (indels can change the length). Equal-length
                    # pairs, such as every ClinVar SNV, give the plain difference.
                    delta_raw = torch.zeros_like(alt_raw)
                    delta_raw[:n] = alt_raw[:n] - ref_raw[:n]
                    blocks.append(_project(ref_raw))
                    if self.dna_fusion_mode == "delta_full":
                        blocks.append(_project(alt_raw))
                    blocks.append(_project(delta_raw))
                result.append(torch.cat(blocks, dim=0))
            return result

        # "concat" (default): project all embeddings at once, then
        # group by batch item using the attention mask to drop padding.
        projected_states = _project(hidden_states)
        result = [[] for _ in range(batch_size)]
        for seq_idx, batch_idx in enumerate(batch_idx_map):
            seq_embedding = projected_states[seq_idx][dna_tokenized["attention_mask"][seq_idx].to(projected_states.device).bool()]
            result[batch_idx].append(seq_embedding)

        # Concatenate embeddings for each batch item
        for i in range(batch_size):
            if result[i]:
                result[i] = torch.cat(result[i], dim=0)
            else:
                # Create empty tensor on the same device as the projection layer
                result[i] = torch.zeros((0, self.text_hidden_size),
                                       device=self.dna_projection.weight.device,
                                       dtype=self.dna_projection.weight.dtype)

        return result

    def _pool_dna_summary(self, emb: torch.Tensor) -> torch.Tensor:
        """Chunk-mean-pool a [n_tokens, text_hidden_size] projected DNA embedding block down to
        self.dna_reinject_len rows: split it into that many contiguous chunks and average each.
        No trainable parameters and no second DNA-encoder pass. If n_tokens < dna_reinject_len,
        the whole-block mean is repeated."""
        k = self.dna_reinject_len
        n = emb.shape[0]
        if n == 0:
            return torch.zeros((k, self.text_hidden_size), device=emb.device, dtype=emb.dtype)
        if n < k:
            return emb.mean(dim=0, keepdim=True).expand(k, -1)
        chunk_bounds = torch.linspace(0, n, k + 1, dtype=torch.long)
        return torch.stack(
            [emb[chunk_bounds[i]:chunk_bounds[i + 1]].mean(dim=0) for i in range(k)],
            dim=0,
        )

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        dna_tokenized: Optional[Dict[str, torch.Tensor]] = None,
        batch_idx_map: Optional[List[int]] = None,
        labels: Optional[torch.Tensor] = None,
        dna_embeds_override: Optional[List[torch.Tensor]] = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Generate text based on DNA and text inputs.

        Args:
            input_ids: Input IDs (used if provided directly)
            attention_mask: Attention mask (used if provided directly)
            dna_tokenized: Tokenized DNA sequences (used if provided directly)
            batch_idx_map: Batch mapping for DNA sequences (used if provided directly)
            labels: Labels for supervised fine-tuning (used if provided directly)
            dna_embeds_override: If given, use these already-projected per-example DNA
                embedding blocks directly instead of recomputing them from dna_tokenized/
                batch_idx_map (which are then ignored), e.g. another example's DNA (used by
                the optional contrastive DNA loss in train_dna_qwen.py). Not supported for
                dna_fusion_mode="cross_attention".
            **kwargs: Additional arguments for generation

        Returns:
            Outputs from the text model
        """
        # Ensure required inputs are available
        if input_ids is None or attention_mask is None:
            raise ValueError("Either 'inputs' or 'input_ids'/'attention_mask' must be provided")

        batch_size = input_ids.shape[0]

        # Get text embeddings from the model's embedding layer
        text_inputs_embeds = self.text_model.get_input_embeddings()(input_ids)

        if dna_embeds_override is not None:
            batch_dna_embeds = dna_embeds_override
        else:
            batch_dna_embeds = self._resolve_dna_context(dna_tokenized, batch_idx_map, batch_size)
        if batch_dna_embeds is not None:
            mask = input_ids == self.dna_token_id
            dna_embeds_flat = torch.cat(batch_dna_embeds, dim=0)

            # Ensure DNA embeddings have the same dtype and device as the text embeddings
            dna_embeds_flat = dna_embeds_flat.to(dtype=text_inputs_embeds.dtype, device=text_inputs_embeds.device)
            # Clone before in-place write: enable_input_require_grads makes this a grad-tracked leaf
            text_inputs_embeds = text_inputs_embeds.clone()
            text_inputs_embeds[mask] = dna_embeds_flat

        if batch_dna_embeds is not None and self.dna_reinject_len > 0:
            summary_mask = input_ids == self.dna_summary_token_id
            if summary_mask.any():
                pooled = [self._pool_dna_summary(emb) for emb in batch_dna_embeds]
                pooled_flat = torch.cat(pooled, dim=0).to(
                    dtype=text_inputs_embeds.dtype, device=text_inputs_embeds.device
                )
                text_inputs_embeds = text_inputs_embeds.clone()
                text_inputs_embeds[summary_mask] = pooled_flat

        # Handle labels if provided (for training)
        if labels is not None:
            pass

        # Forward pass through the text model (loss is computed if labels is provided)
        outputs = self.text_model(
            inputs_embeds=text_inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            **kwargs,
        )

        return outputs

    def generate(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        dna_tokenized: Optional[Dict[str, torch.Tensor]] = None,
        batch_idx_map: Optional[List[int]] = None,
        **generation_kwargs,
    ) -> Union[torch.Tensor, List[str]]:
        """
        Generate text based on DNA and text inputs.

        Args:
            inputs: The preprocessed inputs from the processor (preferred method)
            batch_dna_sequences: List of lists of DNA sequences per batch item (legacy method)
            input_texts: List of input texts (legacy method)
            input_ids: Input IDs (used if provided directly)
            attention_mask: Attention mask (used if provided directly)
            dna_tokenized: Tokenized DNA sequences (used if provided directly)
            batch_idx_map: Batch mapping for DNA sequences (used if provided directly)
            **generation_kwargs: Additional arguments for generation

        Returns:
            Generated token IDs which can be decoded using the processor
        """
        text_inputs_embeds, attention_mask = self.get_prompt_embeddings(
            input_ids=input_ids,
            attention_mask=attention_mask,
            dna_tokenized=dna_tokenized,
            batch_idx_map=batch_idx_map
        )

        text_inputs_embeds = text_inputs_embeds.to(input_ids.device)
        attention_mask = attention_mask.to(input_ids.device)

        # Generation parameters may need adjustment based on model type
        # do not set use_cache = True, things break
        with torch.no_grad():
            outputs = self.text_model.generate(
                inputs_embeds=text_inputs_embeds,
                attention_mask=attention_mask,
                **generation_kwargs,
            )

        return outputs

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
    
        self.text_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        if gradient_checkpointing_kwargs is None:
            gradient_checkpointing_kwargs = {"use_reentrant": False}
        use_reentrant = (
            gradient_checkpointing_kwargs["use_reentrant"]
        )

        print("use_reentrant:", use_reentrant)

        if use_reentrant:
            self.text_model.enable_input_require_grads()
        
        print("gradient_checkpointing_enable for model:", self.text_model.is_gradient_checkpointing)
    
    def train(self, mode: bool = True):
        nn.Module.train(self, False)
        self.text_model.train(mode)
        self.dna_projection.train(mode)

        if hasattr(self, "lm_head"):
            self.lm_head.train(mode)
        self.training = self.text_model.training
        return self

    def get_prompt_embeddings(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        dna_tokenized: Optional[Dict[str, torch.Tensor]] = None,
        batch_idx_map: Optional[List[int]] = None
    ):
        """
        Get prompt embeddings for the model.
        """
        if input_ids is None or attention_mask is None:
            raise ValueError("input_ids and attention_mask must be provided")
    
        batch_size = input_ids.shape[0]

        # Get text embeddings from the model's embedding layer
        text_inputs_embeds = self.text_model.get_input_embeddings()(input_ids)

        if dna_tokenized is not None and batch_idx_map:
            dna_tokenized = {k: v.to(self.device) for k, v in dna_tokenized.items()}

        batch_dna_embeds = self._resolve_dna_context(dna_tokenized, batch_idx_map, batch_size)
        if batch_dna_embeds is not None:
            mask = input_ids == self.dna_token_id
            dna_embeds_flat = torch.cat(batch_dna_embeds, dim=0)

            # Ensure DNA embeddings have the same dtype and device as the text embeddings
            dna_embeds_flat = dna_embeds_flat.to(dtype=text_inputs_embeds.dtype, device=text_inputs_embeds.device)
            text_inputs_embeds[mask] = dna_embeds_flat

        if batch_dna_embeds is not None and self.dna_reinject_len > 0:
            summary_mask = input_ids == self.dna_summary_token_id
            if summary_mask.any():
                pooled = [self._pool_dna_summary(emb) for emb in batch_dna_embeds]
                pooled_flat = torch.cat(pooled, dim=0).to(
                    dtype=text_inputs_embeds.dtype, device=text_inputs_embeds.device
                )
                text_inputs_embeds = text_inputs_embeds.clone()
                text_inputs_embeds[summary_mask] = pooled_flat

        text_inputs_embeds = text_inputs_embeds.to(input_ids.device)
        attention_mask = attention_mask.to(input_ids.device)

        return text_inputs_embeds, attention_mask