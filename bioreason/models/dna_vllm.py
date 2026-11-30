# dna_vllm.py
import os
import glob
from typing import Optional, List, Dict, Any

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoConfig, AutoModelForMaskedLM

from vllm import LLM, SamplingParams
from safetensors import safe_open

from bioreason.models.dl.processing_dl import DLProcessor
from bioreason.models.dl.chat_template_dl import CHAT_TEMPLATE
from bioreason.models.evo2_tokenizer import Evo2Tokenizer, register_evo2_tokenizer
register_evo2_tokenizer()


class DNALLMModel(nn.Module):
    """
    vLLM-backed DNA-LLM for inference with prompt_embeds.

    - Text backbone served by vLLM (no HF forward pass).
    - DNA encoder can be any HF MaskedLM (e.g., NucleotideTransformer) or Evo2.
    - DNA token embeddings are projected to the text hidden size and injected
      by replacing <|dna_pad|> placeholder tokens in the input sequence.
    """

    def __init__(
        self,
        ckpt_dir: str,
        text_model_name: str = "Qwen/Qwen3-4B",
        dna_model_name: Optional[str] = None,
        cache_dir: Optional[str] = None,
        max_length_dna: int = 2048,
        max_length_text: int = 4096,
        text_model_finetune: bool = False,
        dna_model_finetune: bool = False,
        dna_is_evo2: bool = False,
        dna_embedding_layer: Optional[str] = None,
        gpu_memory_utilization: float = 0.4,
        max_model_len: int = 32768,
        ablate_dna: str = "none",
        dna_fusion_mode: str = "concat",
        dna_reinject_len: int = 0,
        ablate_dna_summary: str = "none",
    ):
        """
        Args:
            ckpt_dir: Local directory of the text LLM (with safetensors) or a model ID resolvable by vLLM.
            text_model_name: Used only to select the chat template (you can set it equal to ckpt_dir).
            dna_model_name: HF MaskedLM (e.g., NucleotideTransformer) or Evo2 name/path if dna_is_evo2=True.
            cache_dir: HF cache directory.
            max_length_dna: Maximum DNA length per sequence.
            max_length_text: Max input tokens (pre-embedding replacement) you plan to feed.
            text_model_finetune: Unused by vLLM (kept for interface parity).
            dna_model_finetune: If True and using HF encoder, gradients would be enabled (but we eval() by default).
            dna_is_evo2: Use Evo2 backend for DNA embeddings.
            dna_embedding_layer: Evo2 layer name to extract (required when dna_is_evo2=True).
            gpu_memory_utilization: vLLM GPU memory fraction.
            max_model_len: vLLM max model len.
            ablate_dna: "none" (real DNA embeddings, default), "zero" (replace every
                <|dna_pad|> embedding with zeros -- removes the DNA signal entirely while
                keeping prompt shape/length identical), or "shuffle" (randomly permute the
                projected DNA embedding vectors across their own token positions -- keeps
                the same marginal embedding statistics/magnitude but destroys sequence
                order/content, isolating whether position-specific content matters beyond
                mere presence of a DNA-embedding-shaped signal).
            dna_fusion_mode: "concat" (default), "delta", or "delta_full" -- must match
                whatever the checkpoint being evaluated was trained with (see
                DNALLMModel.__init__ in bioreason/models/dna_llm.py). "delta" replaces the variant DNA block with an explicit
                (variant_raw - reference_raw) difference computed pre-projection.
                "delta_full" keeps the variant block AND appends the delta block, so the
                LLM receives [reference, alt, delta] instead of "delta" mode's
                [reference, delta].
            dna_reinject_len: 0 (default) or the value the checkpoint was trained with
                (train_dna_qwen.py --dna_reinject_len). When > 0, generate() also fills
                <|dna_summary_pad|> positions in the prompt with a chunk-mean-pooled DNA
                summary (see DNALLMModel._pool_dna_summary). All models in the paper use 0.
            ablate_dna_summary: "none"/"zero"/"shuffle" as for ablate_dna, applied only to
                the <|dna_summary_pad|> positions.
        """
        super().__init__()

        if ablate_dna not in ("none", "zero", "shuffle"):
            raise ValueError(f"ablate_dna must be one of none/zero/shuffle, got {ablate_dna!r}")
        if ablate_dna_summary not in ("none", "zero", "shuffle"):
            raise ValueError(f"ablate_dna_summary must be one of none/zero/shuffle, got {ablate_dna_summary!r}")
        if dna_fusion_mode not in ("concat", "delta", "delta_full"):
            raise ValueError(f"dna_fusion_mode must be 'concat', 'delta', or 'delta_full', got {dna_fusion_mode!r}")

        self.text_model_finetune = text_model_finetune
        self.dna_model_finetune = dna_model_finetune
        self.dna_is_evo2 = dna_is_evo2
        self.dna_embedding_layer = dna_embedding_layer
        self.ablate_dna = ablate_dna
        self.ablate_dna_summary = ablate_dna_summary
        self.dna_fusion_mode = dna_fusion_mode
        self.dna_reinject_len = dna_reinject_len

        self.max_length_dna = max_length_dna
        self.max_length_text = max_length_text
        self.max_model_len = max_model_len

        # Non-vLLM components stay on CPU — vLLM owns GPU in exclusive process mode.
        self.device = torch.device("cpu")
        self.dtype = torch.bfloat16

        # Evo2 is initialized BEFORE vLLM. vortex's StripedHyena requires a live CUDA
        # device (explicit torch.cuda.device() context inside __init__; cannot run CPU-only).
        # We init on GPU, move weights to CPU, free GPU cache, then start vLLM.
        # Run with the GPU in shared compute mode, so this process (Evo2) and vLLM's
        # EngineCore subprocess can both hold CUDA contexts.
        if dna_is_evo2:
            if dna_model_name is None:
                raise ValueError("dna_model_name must be provided when dna_is_evo2=True")
            if dna_embedding_layer is None:
                raise ValueError("dna_embedding_layer is required for Evo2.")
            from evo2 import Evo2
            print("[dna_vllm] Initializing Evo2 on GPU (mode=shared allows vLLM coexistence)...")
            self.dna_model = Evo2(dna_model_name)
            self.dna_tokenizer = Evo2Tokenizer(self.dna_model.tokenizer)
            self.dna_hidden_size = self.dna_model.model.config.hidden_size
            # Keep Evo2 on GPU — vortex uses torch.cuda.device() in both __init__ and
            # forward, so CPU placement breaks inference too. mode=shared lets both
            # this process (Evo2, GPU) and vLLM's subprocess (GPU) coexist.
            self.dna_model.model = self.dna_model.model.to(dtype=self.dtype)
            print("[dna_vllm] Evo2 on GPU (bfloat16). Starting vLLM...")

        # Load the text model and tokenizer.
        self.text_model = LLM(
            model=ckpt_dir,
            gpu_memory_utilization=gpu_memory_utilization,
            enable_prompt_embeds=True,
            trust_remote_code=True,
            max_model_len=self.max_model_len,
            dtype=self.dtype,
            enforce_eager=True,
        )

        self.text_tokenizer = AutoTokenizer.from_pretrained(
            ckpt_dir,
            trust_remote_code=True
        )
        self.text_config = AutoConfig.from_pretrained(
            ckpt_dir,
            trust_remote_code=True
        )

        # Chat template + pad token
        self.text_tokenizer.chat_template = CHAT_TEMPLATE
        self.text_tokenizer.pad_token = self.text_tokenizer.eos_token

        # Add DNA special tokens
        new_tokens = ["<|dna_start|>", "<|dna_pad|>", "<|dna_end|>", "<|dna_summary_pad|>"]
        self.text_tokenizer.add_special_tokens({"additional_special_tokens": new_tokens})
        self.dna_token_id = self.text_tokenizer.convert_tokens_to_ids("<|dna_pad|>")
        self.dna_summary_token_id = self.text_tokenizer.convert_tokens_to_ids("<|dna_summary_pad|>")

        # Initialize local embedding layer on CPU
        self._embedding_layer = nn.Embedding(
            self.text_config.vocab_size, self.text_config.hidden_size
        ).to(dtype=self.dtype)
        print(
            f"🧬 Initialized local embedding layer with shape: "
            f"({self.text_config.vocab_size}, {self.text_config.hidden_size})"
        )

        # Load embedding weights from checkpoint onto CPU
        safetensors_path = os.path.join(ckpt_dir, "model.safetensors")
        if os.path.exists(safetensors_path):
            with safe_open(safetensors_path, framework="pt", device="cpu") as f:
                embed_weights = f.get_tensor("model.embed_tokens.weight")
                self._embedding_layer.weight.data = embed_weights.to(dtype=self.dtype)
                print(f"✅ Loaded embedding weights from '{safetensors_path}'")
        else:
            shard_files = sorted(glob.glob(os.path.join(ckpt_dir, "model-*.safetensors")))
            if not shard_files:
                raise FileNotFoundError(f"No safetensors files found in {ckpt_dir}")

            print(f"🧬 Found {len(shard_files)} sharded checkpoint files.")
            loaded = False
            for shard_file in shard_files:
                with safe_open(shard_file, framework="pt", device="cpu") as f:
                    if "model.embed_tokens.weight" in f.keys():
                        embed_weights = f.get_tensor("model.embed_tokens.weight")
                        self._embedding_layer.weight.data = embed_weights.to(dtype=self.dtype)
                        print(f"✅ Loaded embedding weights from shard: '{shard_file}'")
                        loaded = True
                        break
            if not loaded:
                raise RuntimeError("Embedding weights not found in any shard.")

        print(f"🧬 Embedding layer on CPU (vLLM owns GPU in exclusive mode).")

        # Evo2 was already initialized before vLLM (see pre-LLM block above).
        # Only non-Evo2 encoders are loaded here (they don't need GPU).
        if not dna_is_evo2:
            if dna_model_name is None:
                raise ValueError("dna_model_name must be provided for HF DNA encoders")
            self.dna_model = AutoModelForMaskedLM.from_pretrained(
                dna_model_name, cache_dir=cache_dir, trust_remote_code=True
            )
            self.dna_tokenizer = AutoTokenizer.from_pretrained(dna_model_name, trust_remote_code=True)
            self.dna_hidden_size = self.dna_model.config.hidden_size
            self.dna_model = self.dna_model.to(dtype=self.dtype)  # CPU only

        self.text_hidden_size = self.text_config.hidden_size

        # Create projection layer on CPU
        self.dna_projection = nn.Linear(self.dna_hidden_size, self.text_hidden_size).to(
            dtype=self.dtype  # CPU only
        )
        self.dna_proj_norm = nn.LayerNorm(self.text_hidden_size).to(dtype=self.dtype)

        # Load custom components (projection weights) onto CPU
        self.load_custom_components(ckpt_dir)

        # Set models to eval mode
        self._setup_default_eval_mode()

        # Create processor for handling inputs
        self.processor = DLProcessor(tokenizer=self.text_tokenizer, dna_tokenizer=self.dna_tokenizer)

    def _setup_default_eval_mode(self):
        """
        Set all model components to eval mode with frozen parameters by default.
        Note: Text model parameter freezing is skipped since vLLM handles it.
        """
        if self.dna_is_evo2:
            self.dna_model.model.eval()
            for p in self.dna_model.model.parameters():
                p.requires_grad = False
        else:
            self.dna_model.eval()
            for p in self.dna_model.parameters():
                p.requires_grad = False

        self.dna_projection.eval()
        for p in self.dna_projection.parameters():
            p.requires_grad = False
        self.dna_proj_norm.eval()
        for p in self.dna_proj_norm.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def process_dna_embeddings(
        self,
        dna_tokenized: Dict[str, torch.Tensor],
        batch_idx_map: List[int],
        batch_size: int,
    ) -> List[torch.Tensor]:
        """
        Returns a list of length `batch_size`. Each item is a (T_i, H_text) tensor containing
        the concatenated (projected) DNA embeddings for that batch sample.
        All computation runs on CPU; vLLM will handle GPU internally.
        """
        if self.dna_is_evo2:
            if self.dna_embedding_layer is None:
                raise ValueError("dna_embedding_layer must be set for Evo2.")
            evo2_device = next(self.dna_model.model.parameters()).device
            hidden_states_list = []
            seq_count = dna_tokenized["input_ids"].shape[0]
            for seq_idx in range(seq_count):
                input_ids = dna_tokenized["input_ids"][seq_idx : seq_idx + 1].to(evo2_device)
                _, embeddings = self.dna_model(
                    input_ids,
                    return_embeddings=True,
                    layer_names=[self.dna_embedding_layer],
                )
                seq_embeddings = embeddings[self.dna_embedding_layer].squeeze(0).cpu()  # (L, H_dna)
                if len(hidden_states_list) == 0:
                    print(f"[DBG] evo2 embed: shape={seq_embeddings.shape} dtype={seq_embeddings.dtype} nan={torch.isnan(seq_embeddings).any().item()} inf={torch.isinf(seq_embeddings).any().item()} mean={seq_embeddings.float().mean().item():.4f} std={seq_embeddings.float().std().item():.4f} max={seq_embeddings.float().abs().max().item():.4f}")
                hidden_states_list.append(seq_embeddings)
            hidden_states = torch.stack(hidden_states_list) if hidden_states_list else torch.empty(0)
        else:
            outputs = self.dna_model(
                input_ids=dna_tokenized["input_ids"],
                attention_mask=dna_tokenized["attention_mask"],
                output_hidden_states=True,
            )
            hidden_states = outputs.hidden_states[-1]  # (N, L, H_dna)

        hidden_states = hidden_states.to(
            device=self.dna_projection.weight.device, dtype=self.dna_projection.weight.dtype
        )

        def _project(x: torch.Tensor) -> torch.Tensor:
            return self.dna_proj_norm(self.dna_projection(x))

        if self.dna_fusion_mode in ("delta", "delta_full"):
            # Group RAW (unprojected) per-sequence embeddings by batch item first, using
            # the attention mask to drop padding, so ref/alt subtraction happens in
            # DNA-encoder space before the shared projection. Mirrors dna_llm.py exactly.
            raw_by_batch: List[List[torch.Tensor]] = [[] for _ in range(batch_size)]
            for seq_idx, b_idx in enumerate(batch_idx_map):
                mask = dna_tokenized["attention_mask"][seq_idx].to(hidden_states.device).bool()
                raw_by_batch[b_idx].append(hidden_states[seq_idx][mask])

            out: List[torch.Tensor] = []
            for seqs in raw_by_batch:
                if not seqs:
                    out.append(torch.zeros((0, self.text_hidden_size),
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
                out.append(torch.cat(blocks, dim=0))
            return out

        # "concat" (default): project all embeddings at once, then
        # group by batch item.
        projected = _project(hidden_states)  # (N, L, H_text)
        per_batch: List[List[torch.Tensor]] = [[] for _ in range(batch_size)]
        for seq_idx, b_idx in enumerate(batch_idx_map):
            valid_len = int(dna_tokenized["attention_mask"][seq_idx].sum().item())
            seq_embed = projected[seq_idx, :valid_len]  # (valid_len, H_text)
            per_batch[b_idx].append(seq_embed)

        out: List[torch.Tensor] = []
        for i in range(batch_size):
            if per_batch[i]:
                out.append(torch.cat(per_batch[i], dim=0))
            else:
                out.append(torch.zeros((0, self.text_hidden_size), device=projected.device, dtype=projected.dtype))
        return out

    def _pool_dna_summary(self, emb: torch.Tensor) -> torch.Tensor:
        """Chunk-mean-pool a [n_tokens, text_hidden_size] projected DNA embedding block down to
        self.dna_reinject_len rows (same computation as DNALLMModel._pool_dna_summary)."""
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

    # HF forward path is disabled; use .generate()
    def forward(self, *args, **kwargs):
        raise RuntimeError("HF forward is not supported with vLLM. Use .generate() with prompt_embeds.")

    def generate(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        dna_tokenized: Optional[Dict[str, torch.Tensor]] = None,
        batch_idx_map: Optional[List[int]] = None,
        return_token_ids: bool = False,
        **generation_kwargs: Any,
    ) -> List[str]:
        """
        Replace <|dna_pad|> (and, if dna_reinject_len > 0 and present, <|dna_summary_pad|>)
        token positions with projected/pooled DNA embeddings, then call vLLM. All tensor
        ops run on CPU; vLLM moves prompt_embeds to GPU internally.

        Args:
            input_ids: (B, T) token ids (already templated and containing <|dna_pad|>
                placeholders, and optionally <|dna_summary_pad|> placeholders)
            attention_mask: (B, T) mask (unused by vLLM; kept for parity)
            dna_tokenized: Tokenized DNA inputs (N sequences) aligned with batch_idx_map
            batch_idx_map: List of length N mapping each DNA sequence to its batch item [0..B-1]
            return_token_ids: if True, also return the generated token id lists.
            generation_kwargs:
                temperature, top_p, max_new_tokens, stop (list of strings),
                include_stop_str_in_output (bool), etc.

        Returns:
            List[str] decoded generations (length B), or (List[str], List[List[int]]) if
            return_token_ids=True.
        """
        if input_ids is None or attention_mask is None:
            raise ValueError("input_ids and attention_mask must be provided")

        batch_size = input_ids.shape[0]

        # All ops on CPU — vLLM owns GPU in exclusive process mode
        input_ids = input_ids.to("cpu")
        text_inputs_embeds = self._embedding_layer(input_ids)  # (B, T, H) on CPU
        print(f"[DBG] text embed: mean={text_inputs_embeds.float().mean().item():.4f} std={text_inputs_embeds.float().std().item():.4f} max={text_inputs_embeds.float().abs().max().item():.4f}")

        # Inject DNA embeddings where <|dna_pad|> appears
        batch_dna_embeds = None
        if dna_tokenized is not None and batch_idx_map is not None:
            dna_tokenized = {k: v.to("cpu") for k, v in dna_tokenized.items()}
            batch_dna_embeds = self.process_dna_embeddings(dna_tokenized, batch_idx_map, batch_size)

            mask = (input_ids == self.dna_token_id)  # (B, T)
            n_dna_tokens = int(mask.sum().item())

            dna_embeds_flat = torch.cat(batch_dna_embeds, dim=0)  # (sum_T_i, H)
            n_dna_features = int(dna_embeds_flat.shape[0])

            if n_dna_features != n_dna_tokens:
                raise ValueError(
                    f"DNA features and DNA tokens do not match: features {n_dna_features}, tokens {n_dna_tokens}"
                )

            dna_embeds_flat = dna_embeds_flat.to(dtype=text_inputs_embeds.dtype, device="cpu")

            if self.ablate_dna == "zero":
                dna_embeds_flat = torch.zeros_like(dna_embeds_flat)
            elif self.ablate_dna == "shuffle":
                perm = torch.randperm(dna_embeds_flat.shape[0])
                dna_embeds_flat = dna_embeds_flat[perm]

            text_inputs_embeds[mask] = dna_embeds_flat

        if batch_dna_embeds is not None and self.dna_reinject_len > 0:
            summary_mask = (input_ids == self.dna_summary_token_id)
            if summary_mask.any():
                pooled = [self._pool_dna_summary(emb) for emb in batch_dna_embeds]
                pooled_flat = torch.cat(pooled, dim=0).to(dtype=text_inputs_embeds.dtype, device="cpu")

                if self.ablate_dna_summary == "zero":
                    pooled_flat = torch.zeros_like(pooled_flat)
                elif self.ablate_dna_summary == "shuffle":
                    perm = torch.randperm(pooled_flat.shape[0])
                    pooled_flat = pooled_flat[perm]

                n_summary_tokens = int(summary_mask.sum().item())
                if pooled_flat.shape[0] != n_summary_tokens:
                    raise ValueError(
                        f"Pooled DNA summary rows ({pooled_flat.shape[0]}) do not match "
                        f"<|dna_summary_pad|> token count ({n_summary_tokens})"
                    )
                text_inputs_embeds[summary_mask] = pooled_flat

        # Build vLLM SamplingParams
        sampling_params = SamplingParams(
            temperature=generation_kwargs.get("temperature", 0.7),
            top_p=generation_kwargs.get("top_p", 0.9),
            max_tokens=generation_kwargs.get("max_new_tokens", 256),
            stop=generation_kwargs.get("stop", ["<|im_end|>"]),
            include_stop_str_in_output=generation_kwargs.get("include_stop_str_in_output", False),
            n=generation_kwargs.get("n", 1),
            allowed_token_ids=generation_kwargs.get("allowed_token_ids"),  # forced choice (trace interventions)
        )

        # Construct per-sample requests with prompt_embeds (CPU tensors — vLLM moves to GPU internally)
        # Drop left-padding positions (batch > 1) so padded prompts match unpadded ones; matches
        # the GRPO trainer's vLLM path. No-op for B=1 / unpadded input.
        keep = attention_mask.to("cpu").bool()
        requests = [{"prompt_embeds": text_inputs_embeds[i][keep[i]]} for i in range(batch_size)]

        # Generate
        vllm_outputs = self.text_model.generate(requests, sampling_params=sampling_params)

        # n > 1 (e.g. GRPO pass-rate probing): return all n samples per prompt, (B, n) nested list.
        if generation_kwargs.get("n", 1) > 1:
            return [[o.text for o in out.outputs] for out in vllm_outputs]

        texts = [out.outputs[0].text for out in vllm_outputs]
        if return_token_ids:
            token_ids = [list(out.outputs[0].token_ids) for out in vllm_outputs]
            return texts, token_ids
        return texts

    def load_custom_components(self, llm_dir: str) -> None:
        """
        Load trained dna_projection and dna_proj_norm onto CPU.
        """
        projection_path = os.path.join(llm_dir, "dna_projection.pt")
        if os.path.exists(projection_path):
            state = torch.load(projection_path, map_location="cpu")
            # Split combined state dict if it contains norm keys
            proj_state = {k: v for k, v in state.items() if not k.startswith("norm.")}
            norm_state = {k[len("norm."):]: v for k, v in state.items() if k.startswith("norm.")}
            self.dna_projection.load_state_dict(proj_state, strict=True)
            self.dna_projection = self.dna_projection.to(dtype=self.dtype)
            if norm_state:
                self.dna_proj_norm.load_state_dict(norm_state, strict=True)
                self.dna_proj_norm = self.dna_proj_norm.to(dtype=self.dtype)
            print(f"✅ Loaded DNA projection from {projection_path}")
        else:
            raise FileNotFoundError(f"DNA projection not found at {projection_path}")
