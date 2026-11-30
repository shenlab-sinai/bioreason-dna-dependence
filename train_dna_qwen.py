import collections
import csv
import gc
import os
import time
import traceback
from argparse import ArgumentParser
from functools import partial
from typing import *

import pandas as pd
import torch
import torch.nn.functional as F
import wandb
from datasets import Dataset, DatasetDict, concatenate_datasets
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup
from transformers.tokenization_utils_base import BatchEncoding

import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.loggers.wandb import _add_prefix
from pytorch_lightning.utilities.rank_zero import rank_zero_only as _rank_zero_only


class _CleanWandbLogger(WandbLogger):
    """Passes step as wandb's step= arg instead of a logged value, preventing
    the trainer/global_step vs trainer/global_step2 column-name conflict."""

    @_rank_zero_only
    def log_metrics(self, metrics, step=None):
        metrics = _add_prefix(metrics, self._prefix, self.LOGGER_JOIN_CHAR)
        if step is not None:
            self.experiment.log(metrics, step=step)
        else:
            self.experiment.log(metrics)
from pytorch_lightning.strategies import DeepSpeedStrategy

from bioreason.dataset.kegg import get_format_kegg_function, qwen_dna_collate_fn
from bioreason.dataset.utils import truncate_dna
from bioreason.dataset.variant_effect import (
    clean_variant_effect_example,
    clean_variant_effect_non_snv_example,
    get_format_variant_effect_function,
    get_format_clinvar_reasoning_function,
    get_format_clinvar_variant_effect_function,
    canonicalize_variant_effect_question,
)
from bioreason.models.dl.processing_dl import DLProcessor
from bioreason.models.dna_llm import DNALLMModel, get_target_modules

from bioreason.models.evo2_tokenizer import register_evo2_tokenizer
register_evo2_tokenizer()

# Set start method to 'spawn' for CUDA compatibility with multiprocessing
torch.multiprocessing.set_sharing_strategy("file_system")
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def load_bioR_tasks_config(config_name: str, cache_dir: str) -> DatasetDict:
    """    Load a named config of wanglab/bioR_tasks from the local Hugging Face cache snapshot with the
        fastparquet engine (avoids PyArrow's 'Repetition level histogram size mismatch' error).
        
    """
    import glob

    snapshot_root = os.path.join(cache_dir, "datasets--wanglab--bioR_tasks", "snapshots")
    if not os.path.isdir(snapshot_root):
        raise FileNotFoundError(
            f"bioR_tasks cache not found at {snapshot_root}. "
            "Download the dataset with proxies enabled first."
        )

    snapshots = sorted(
        d for d in os.listdir(snapshot_root)
        if os.path.isdir(os.path.join(snapshot_root, d))
    )
    if not snapshots:
        raise FileNotFoundError(f"No snapshots in {snapshot_root}")

    data_dir = os.path.join(snapshot_root, snapshots[-1], config_name)
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"Config '{config_name}' not found in snapshot {snapshots[-1]}. "
            f"Available: {os.listdir(os.path.join(snapshot_root, snapshots[-1]))}"
        )

    parquet_files = sorted(glob.glob(os.path.join(data_dir, "*.parquet")))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files in {data_dir}")

    split_files: Dict[str, list] = {}
    for pf in parquet_files:
        fname = os.path.basename(pf)
        split = "train" if "train" in fname else "test"
        split_files.setdefault(split, []).append(pf)

    dataset_dict = {}
    for split, files in split_files.items():
        dfs = [pd.read_parquet(f, engine="fastparquet") for f in files]
        df = pd.concat(dfs, ignore_index=True) if len(dfs) > 1 else dfs[0]
        dataset_dict[split] = Dataset.from_pandas(df, preserve_index=False)

    return DatasetDict(dataset_dict)


def load_kegg_local(data_dir: str) -> DatasetDict:
    """
    Load the KEGG dataset from local parquet files (written by fetch_kegg_dataset.py) with
    pandas' pyarrow engine. (fastparquet 2026.5.0 reads a contiguous block of training rows
    with `reasoning` set to None.)

    Args:
        data_dir: Path to the directory containing the parquet files
                  (e.g. /path/to/kegg_data/data/)

    Returns:
        DatasetDict with train, test, and val splits
    """
    # Support both flat dir and HuggingFace-style nested data/ subdir
    data_subdir = os.path.join(data_dir, "data")
    if os.path.isdir(data_subdir):
        data_dir = data_subdir

    splits = {
        "train": "train-00000-of-00001.parquet",
        "test":  "test-00000-of-00001.parquet",
        "val":   "val-00000-of-00001.parquet",
    }

    dataset_dict = {}
    for split, filename in splits.items():
        path = os.path.join(data_dir, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Expected parquet file not found: {path}\n"
                f"Run the download script first to populate {data_dir}"
            )
        df = pd.read_parquet(path, engine="pyarrow")
        n_before = len(df)
        df = df[df["reasoning"].notna()].reset_index(drop=True)
        if len(df) < n_before:
            print(f"[load_kegg_local] {split}: dropped {n_before - len(df)}/{n_before} rows with reasoning=None")
        dataset_dict[split] = Dataset.from_pandas(df, preserve_index=False)

    return DatasetDict(dataset_dict)


class ProjectionSaveCallback(Callback):
    """Save dna_projection.pt at the end of training (can initialize another run via --projection_init_path)."""

    def __init__(self, save_dir: str):
        self.save_dir = save_dir

    def on_train_end(self, trainer, pl_module):
        if trainer.is_global_zero:
            os.makedirs(self.save_dir, exist_ok=True)
            proj_path = os.path.join(self.save_dir, "dna_projection.pt")
            state = pl_module.dna_projection.state_dict()
            for k, v in pl_module.dna_proj_norm.state_dict().items():
                state[f"norm.{k}"] = v
            torch.save(state, proj_path)
            print(f"[ProjectionSaveCallback] Saved projection+norm weights to {proj_path}")


class DNALLMFineTuner(pl.LightningModule):
    """
    PyTorch Lightning module for fine-tuning DNA-LLM models.
    """

    def __init__(self, hparams):
        """
        Initialize the DNALLMFineTuner.

        Args:
            hparams: Hyperparameters for the model and training
        """
        super().__init__()
        self.save_hyperparameters(hparams)

        self.text_model_name = self.hparams.text_model_name
        self.dna_model_name = self.hparams.dna_model_name
        self.cache_dir = self.hparams.cache_dir
        self.learning_rate = self.hparams.learning_rate
        self.weight_decay = self.hparams.weight_decay
        self.text_model_finetune = self.hparams.text_model_finetune
        self.dna_model_finetune = self.hparams.dna_model_finetune
        self.lora_rank = self.hparams.lora_rank
        self.lora_alpha = self.hparams.lora_alpha
        self.lora_dropout = self.hparams.lora_dropout
        self.max_length_dna = self.hparams.max_length_dna
        self.max_length_text = self.hparams.max_length_text
        self.dna_is_evo2 = self.hparams.dna_is_evo2
        self.dna_embedding_layer = self.hparams.dna_embedding_layer
        self.return_answer_in_batch = self.hparams.return_answer_in_batch
        self.merge_val_test_set = self.hparams.merge_val_test_set
        self.dna_contrastive_weight = self.hparams.dna_contrastive_weight
        self.dna_contrastive_margin = self.hparams.dna_contrastive_margin
        # Rolling buffer of (detached DNA embedding, token count) from recent training steps,
        # used as "wrong DNA" negatives by the optional contrastive DNA loss.
        self._dna_embed_buffer = collections.deque(maxlen=self.hparams.dna_contrastive_buffer_size)

        # Store dataset configuration
        self.dataset_type = self.hparams.dataset_type

        # Load model
        self.model = DNALLMModel(
            text_model_name=self.text_model_name,
            dna_model_name=self.dna_model_name,
            cache_dir=self.cache_dir,
            max_length_dna=self.max_length_dna,
            max_length_text=self.max_length_text,
            text_model_finetune=self.text_model_finetune,
            dna_model_finetune=self.dna_model_finetune,
            dna_is_evo2=self.dna_is_evo2,
            dna_embedding_layer=self.dna_embedding_layer,
            dna_fusion_mode=self.hparams.dna_fusion_mode,
            cross_attn_every_n_layers=self.hparams.cross_attn_every_n_layers,
            cross_attn_heads=self.hparams.cross_attn_heads,
            dna_reinject_len=(self.hparams.dna_reinject_template_len
                              if getattr(self.hparams, "dna_reinject_template_len", None) is not None
                              else self.hparams.dna_reinject_len),
        )

        self.text_model = self.model.text_model
        self.dna_model = self.model.dna_model
        self.dna_projection = self.model.dna_projection
        self.dna_proj_norm = self.model.dna_proj_norm

        if self.hparams.projection_init_path:
            state = torch.load(self.hparams.projection_init_path, map_location="cpu")
            proj_state = {k: v for k, v in state.items() if not k.startswith("norm.")}
            norm_state = {k[len("norm."):]: v for k, v in state.items() if k.startswith("norm.")}
            self.dna_projection.load_state_dict(proj_state)
            if norm_state:
                self.dna_proj_norm.load_state_dict(norm_state)
            print(f"[projection] Loaded pre-trained weights from {self.hparams.projection_init_path}")

        # Load tokenizer for target text
        self.tokenizer = self.model.text_tokenizer

        # Qwen3's "</think>" is a single special token; its position separates the final
        # "Answer: X" span from the reasoning tokens before it (see _answer_only_loss).
        self._think_end_token_id = self.tokenizer.convert_tokens_to_ids("</think>")

        # Prepare model for training
        self.lora_config = self._prep_for_training()

    def _prep_for_training(self) -> LoraConfig:
        """
        Load and configure the DNALLMModel.
        """

        # Freeze DNA encoder parameters
        if self.dna_model_finetune:
            pass
        else:
            if self.dna_is_evo2:
                for param in self.dna_model.model.parameters():
                    param.requires_grad = False
            else:
                for param in self.dna_model.parameters():
                    param.requires_grad = False

        if self.text_model_finetune:
            target_modules = get_target_modules(self)

            lora_config = LoraConfig(
                r=self.lora_rank,
                lora_alpha=self.lora_alpha,
                lora_dropout=self.lora_dropout,
                target_modules=target_modules,
                init_lora_weights="gaussian",
                bias="none",
                task_type="CAUSAL_LM",
            )

            # Prepare text model for training
            self.text_model = prepare_model_for_kbit_training(self.text_model)
            self.text_model = get_peft_model(self.text_model, lora_config)

            # Cross-attention adapters (dna_fusion_mode="cross_attention") live inside
            # text_model's own module tree (wrapped decoder layers), so peft's adapter-
            # freezing pass above just froze them along with the rest of the base LLM --
            # re-enable them here. No-op when dna_fusion_mode != "cross_attention".
            self.model.unfreeze_cross_attention()
        else:
            # Freeze text model parameters
            for param in self.text_model.parameters():
                param.requires_grad = False
            # Gradient must still flow through frozen text_model back to projection inputs.
            # Without checkpointing, all attention activations are stored (~10+ GiB for long sequences).
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.text_model.enable_input_require_grads()

        # Make projection layer trainable
        for param in self.dna_projection.parameters():
            param.requires_grad = True

        return lora_config if self.text_model_finetune else None

    def _answer_only_loss(self, input_ids: torch.Tensor, logits: torch.Tensor, labels: torch.Tensor) -> Optional[torch.Tensor]:
        """
        Cross-entropy over the tokens after the final "</think>" token (the "Answer: X" span),
        computed from the logits of the caller's forward pass. Used by the optional contrastive
        DNA loss, so that its margin depends on the answer rather than on the reasoning text.
        Returns None if there is no "</think>" token or no labelled answer token.
        """
        think_end_positions = (input_ids[0] == self._think_end_token_id).nonzero(as_tuple=True)[0]
        if think_end_positions.numel() == 0:
            return None
        answer_start = think_end_positions[-1].item() + 1
        answer_labels = torch.full_like(labels, -100)
        answer_labels[:, answer_start:] = labels[:, answer_start:]
        shift_logits = logits[:, :-1, :]
        shift_labels = answer_labels[:, 1:]
        if not torch.any(shift_labels != -100):
            return None
        return F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)).float(),
            shift_labels.reshape(-1),
            ignore_index=-100,
        )

    def _step(self, batch: Dict, batch_idx: int, prefix: str) -> torch.Tensor:
        """
        Performs a single step for training, validation, or testing.
        """
        if prefix == "test":
            return {"loss": torch.tensor(0.0, device=self.device)}

        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        labels = batch["labels"].to(self.device) if "labels" in batch else None
        dna_tokenized = batch.get("dna_tokenized")
        if dna_tokenized is not None:
            dna_tokenized = dna_tokenized.to(self.device)
        batch_idx_map = batch.get("batch_idx_map")

        contrastive_loss = None
        dna_pair_found = 0.0
        use_contrastive = (
            prefix == "train"
            and self.dna_contrastive_weight > 0.0
            and dna_tokenized is not None
            and batch_idx_map is not None
            and self.model.dna_fusion_mode != "cross_attention"
        )

        if use_contrastive:
            # Compute the example's own DNA embedding once and reuse it for the forward pass and,
            # detached, as a later step's "wrong DNA" negative (no second DNA-encoder pass).
            dna_embeds_real = self.model.get_dna_embeds(dna_tokenized, batch_idx_map, input_ids.shape[0])
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                dna_embeds_override=dna_embeds_real,
            )
            loss = outputs.loss

            # batch_size is 1 in all runs (gradient accumulation simulates a larger effective
            # batch), so there's no batch dim to shuffle within a single step -- pair
            # against a real embedding from a recent past step instead, requiring an exact
            # token-count match (the fused prompt has a fixed number of <|dna_pad|> slots, so
            # the substitute embedding must have exactly that many rows).
            if input_ids.shape[0] == 1 and dna_embeds_real[0].shape[0] > 0:
                n_tokens = dna_embeds_real[0].shape[0]
                wrong_embed = next(
                    (buf_embed for buf_embed, buf_n in self._dna_embed_buffer if buf_n == n_tokens),
                    None,
                )
                if wrong_embed is not None:
                    outputs_wrong = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                        dna_embeds_override=[wrong_embed],
                    )
                    # The margin uses the answer-only loss (see _answer_only_loss).
                    answer_loss_real = self._answer_only_loss(input_ids, outputs.logits, labels)
                    answer_loss_wrong = self._answer_only_loss(input_ids, outputs_wrong.logits, labels)
                    if answer_loss_real is not None and answer_loss_wrong is not None:
                        contrastive_loss = torch.relu(
                            self.dna_contrastive_margin - (answer_loss_wrong - answer_loss_real)
                        )
                        dna_pair_found = 1.0
                self._dna_embed_buffer.append((dna_embeds_real[0].detach(), n_tokens))
        else:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                dna_tokenized=dna_tokenized,
                batch_idx_map=batch_idx_map,
                labels=labels,
            )
            loss = outputs.loss

        total_loss = loss if contrastive_loss is None else loss + self.dna_contrastive_weight * contrastive_loss

        if (prefix == "train" and (self.global_step % 3000 == 0)) or (prefix == "val" and (batch_idx % 300 == 0)):
            try:
                example_idx = 0

                print(
                    f"\n=== Sample Generation (step {self.global_step} / {self.trainer.estimated_stepping_batches}) ==="  # noqa
                )

                assistant_start_marker = "<|im_start|>assistant\n"
                assistant_marker_tokens = self.tokenizer.encode(assistant_start_marker, add_special_tokens=False)
                marker_tensor = torch.tensor(assistant_marker_tokens, device=input_ids.device)
                marker_len = len(assistant_marker_tokens)

                non_pad = (input_ids[example_idx] != self.tokenizer.pad_token_id).nonzero(as_tuple=True)[0]
                if len(non_pad) > 0:
                    start_idx = non_pad[0].item()
                else:
                    start_idx = 0

                matches = []
                for pos in range(start_idx, input_ids.size(1) - marker_len + 1):
                    if torch.all(input_ids[example_idx, pos : pos + marker_len] == marker_tensor):
                        matches.append(pos)
                        break

                assistant_pos = matches[0] if matches else None

                if assistant_pos is not None:
                    gen_input_ids = input_ids[
                        example_idx : example_idx + 1, start_idx : assistant_pos + marker_len
                    ]
                    gen_attention_mask = attention_mask[
                        example_idx : example_idx + 1, start_idx : assistant_pos + marker_len
                    ]

                    example_dna_data = None
                    example_batch_map = None

                    if dna_tokenized is not None and batch_idx_map is not None:
                        example_indices = [i for i, idx in enumerate(batch_idx_map) if idx == example_idx]

                        if len(example_indices) > 0:
                            example_dna_data = BatchEncoding(
                                {
                                    "input_ids": dna_tokenized.input_ids[example_indices].to(self.device),
                                    "attention_mask": dna_tokenized.attention_mask[example_indices].to(self.device),
                                }
                            )
                            example_batch_map = [0] * len(example_indices)

                    with torch.no_grad():
                        generated = self.model.generate(
                            input_ids=gen_input_ids,
                            attention_mask=gen_attention_mask,
                            dna_tokenized=example_dna_data,
                            batch_idx_map=example_batch_map,
                            max_new_tokens=800,
                            do_sample=False,
                        )

                    user_input = self.tokenizer.decode(gen_input_ids[0], skip_special_tokens=False).strip()
                    generation = self.tokenizer.decode(generated[0], skip_special_tokens=False).strip()

                    del generated, gen_input_ids, gen_attention_mask, example_dna_data, example_batch_map
                    gc.collect()

                    print(f"=====[Sample {prefix} {batch_idx}]=====")
                    print(f"=====[User input]=====\n{user_input}")
                    print(f"=====[Complete generation]=====\n{generation}")

                    ground_truth = ""
                    if labels is not None:
                        valid_label_pos = (labels[example_idx] != -100).nonzero(as_tuple=True)[0]

                        if len(valid_label_pos) > 0:
                            if valid_label_pos[0] >= assistant_pos + marker_len:
                                ground_truth = self.tokenizer.decode(
                                    input_ids[example_idx, valid_label_pos], skip_special_tokens=False
                                ).strip()
                                print(f"=====[Ground truth]=====\n{ground_truth}")

                    timestamp = time.time()
                    step_id = f"gen_{self.global_step}-{timestamp}"
                    wandb_logger = self.logger.experiment
                    wandb_logger.log(
                        {
                            step_id: wandb.Table(
                                columns=["timestamp", "prefix", "batch_idx", "user_input", "generation", "ground_truth"],
                                data=[[timestamp, prefix, batch_idx, user_input, generation, ground_truth]],
                            )
                        },
                        commit=False,  # no explicit step: wandb's internal step runs ahead of global_step, so step=global_step got dropped
                    )

                    del user_input, generation, ground_truth
                    torch.cuda.empty_cache()
                    gc.collect()

                else:
                    print("No assistant marker found in the input sequence")

            except Exception as e:
                print(f"Error during sample generation: {str(e)}")
                traceback.print_exc()

        if prefix != "test":
            current_lr = self.lr_schedulers().get_last_lr()[0]
        else:
            current_lr = 0

        # {prefix}_loss/{prefix}_loss_epoch log the real (correctly-paired) LM loss, not
        # total_loss, so val_loss_epoch stays comparable across runs regardless of this flag.
        self.log(f"{prefix}_loss", loss, on_step=True, on_epoch=False, prog_bar=True, logger=True)
        self.log(f"{prefix}_loss_epoch", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)

        if use_contrastive:
            self.log(f"{prefix}_dna_contrastive_pair_found", dna_pair_found, on_step=True, on_epoch=False, logger=True)
            if contrastive_loss is not None:
                self.log(f"{prefix}_dna_contrastive_loss", contrastive_loss, on_step=True, on_epoch=False, prog_bar=True, logger=True)
                self.log(f"{prefix}_total_loss", total_loss, on_step=True, on_epoch=False, logger=True)

        if prefix != "test":
            self.log("lr", current_lr, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)

        return total_loss

    def training_step(self, batch: Dict, batch_idx: int) -> torch.Tensor:
        return self._step(batch, batch_idx, prefix="train")

    def validation_step(self, batch: Dict, batch_idx: int) -> torch.Tensor:
        return self._step(batch, batch_idx, prefix="val")

    def test_step(self, batch: Dict, batch_idx: int) -> torch.Tensor:
        return self._step(batch, batch_idx, prefix="test")

    def configure_optimizers(self):
        proj_params = list(self.dna_projection.parameters()) + list(self.dna_proj_norm.parameters())
        proj_ids = {id(p) for p in proj_params}

        cross_attn_gate_params = [p for name, p in self.named_parameters()
                                   if p.requires_grad and ".xattn_gate." in name and id(p) not in proj_ids]
        cross_attn_content_params = [p for name, p in self.named_parameters()
                                      if p.requires_grad and ".cross_attn." in name
                                      and ".xattn_gate." not in name and id(p) not in proj_ids]
        cross_attn_ids = {id(p) for p in cross_attn_gate_params + cross_attn_content_params}

        base_params = [p for p in self.parameters()
                       if p.requires_grad and id(p) not in proj_ids and id(p) not in cross_attn_ids]

        proj_lr = self.learning_rate * self.hparams.projection_lr_mult
        cross_attn_content_lr = self.learning_rate * self.hparams.cross_attn_lr_mult
        cross_attn_gate_lr = self.learning_rate * self.hparams.cross_attn_gate_lr_mult
        param_group_list = []
        if base_params:
            param_group_list.append({"params": base_params, "lr": self.learning_rate})
        param_group_list.append({"params": proj_params, "lr": proj_lr})
        if cross_attn_content_params:
            param_group_list.append({"params": cross_attn_content_params, "lr": cross_attn_content_lr})
        if cross_attn_gate_params:
            param_group_list.append({"params": cross_attn_gate_params, "lr": cross_attn_gate_lr})
        optimizer = AdamW(param_group_list, weight_decay=self.weight_decay)

        total_steps = self.trainer.estimated_stepping_batches
        warmup_steps = int(0.1 * total_steps)

        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

        return [optimizer], [{"scheduler": scheduler, "interval": "step"}]

    def _load_kegg_dataset(self) -> DatasetDict:
        """
        Load the KEGG dataset from local parquet files (load_kegg_local).
        Falls back to the Hugging Face Hub if offline mode is not set.
        """
        local_dir = self.hparams.kegg_data_dir_local
        if local_dir and os.path.isdir(local_dir):
            return load_kegg_local(local_dir)
        # Fallback: try HuggingFace Hub (requires network + working PyArrow)
        from datasets import load_dataset as hf_load_dataset
        return hf_load_dataset(self.hparams.kegg_data_dir_huggingface)

    def train_dataloader(self) -> DataLoader:
        """Create and return the training DataLoader."""

        if self.hparams.dataset_type == "kegg":
            dataset = self._load_kegg_dataset()
            dataset = dataset.map(get_format_kegg_function(self.hparams.model_type))

            labels = []
            for split, data in dataset.items():
                labels.extend(data["answer"])
            self.labels = sorted(list(set(labels)))

            train_dataset = dataset["train"]

            if self.hparams.truncate_dna_per_side:
                train_dataset = train_dataset.map(
                    truncate_dna, fn_kwargs={"truncate_dna_per_side": self.hparams.truncate_dna_per_side}
                )

            processor = DLProcessor(
                tokenizer=self.model.text_tokenizer,
                dna_tokenizer=self.model.dna_tokenizer,
            )

            collate_fn = partial(
                qwen_dna_collate_fn,
                processor=processor,
                max_length_text=self.max_length_text,
                max_length_dna=self.max_length_dna,
                return_answer_in_batch=self.return_answer_in_batch,
                dna_fusion_mode=self.hparams.dna_fusion_mode,
                dna_reinject_len=(self.hparams.dna_reinject_template_len
                              if getattr(self.hparams, "dna_reinject_template_len", None) is not None
                              else self.hparams.dna_reinject_len),
            )

        elif self.hparams.dataset_type == "variant_effect_coding":
            from datasets import load_dataset as hf_load_dataset
            dataset = hf_load_dataset(self.hparams.variant_effect_coding_data_dir_huggingface)
            if self.hparams.canonicalize_variant_effect_question:
                dataset = dataset.map(canonicalize_variant_effect_question)
            cleaned_dataset = dataset.map(clean_variant_effect_example)
            dataset = dataset.map(get_format_variant_effect_function(self.hparams.model_type))

            labels = []
            for split, data in cleaned_dataset.items():
                labels.extend(data["answer"])
            self.labels = sorted(list(set(labels)))

            # Carve 5% of train as val so the HF test set stays unseen during training.
            train_val_split = dataset["train"].train_test_split(test_size=0.05, seed=42)
            train_dataset = train_val_split["train"]

            if self.hparams.truncate_dna_per_side:
                train_dataset = train_dataset.map(
                    truncate_dna, fn_kwargs={"truncate_dna_per_side": self.hparams.truncate_dna_per_side}
                )

            processor = DLProcessor(
                tokenizer=self.model.text_tokenizer,
                dna_tokenizer=self.model.dna_tokenizer,
            )

            collate_fn = partial(
                qwen_dna_collate_fn,
                processor=processor,
                max_length_text=self.max_length_text,
                max_length_dna=self.max_length_dna,
                return_answer_in_batch=self.return_answer_in_batch,
                dna_fusion_mode=self.hparams.dna_fusion_mode,
                dna_reinject_len=(self.hparams.dna_reinject_template_len
                              if getattr(self.hparams, "dna_reinject_template_len", None) is not None
                              else self.hparams.dna_reinject_len),
            )

        elif self.hparams.dataset_type == "variant_effect_non_snv":
            from datasets import load_dataset as hf_load_dataset
            dataset = hf_load_dataset(self.hparams.variant_effect_non_snv_data_dir_huggingface)
            dataset = dataset.map(clean_variant_effect_non_snv_example)
            cleaned_dataset = dataset.map(clean_variant_effect_example)
            dataset = dataset.rename_column("mutated_sequence", "variant_sequence")

            labels = []
            for split, data in cleaned_dataset.items():
                labels.extend(data["answer"])
            self.labels = sorted(list(set(labels)))

            train_dataset = dataset["train"]

            if self.hparams.truncate_dna_per_side:
                train_dataset = train_dataset.map(
                    truncate_dna, fn_kwargs={"truncate_dna_per_side": self.hparams.truncate_dna_per_side}
                )
            train_dataset = train_dataset.map(get_format_variant_effect_function(self.hparams.model_type))

            processor = DLProcessor(
                tokenizer=self.model.text_tokenizer,
                dna_tokenizer=self.model.dna_tokenizer,
            )

            collate_fn = partial(
                qwen_dna_collate_fn,
                processor=processor,
                max_length_text=self.max_length_text,
                max_length_dna=self.max_length_dna,
                return_answer_in_batch=self.return_answer_in_batch,
                dna_fusion_mode=self.hparams.dna_fusion_mode,
                dna_reinject_len=(self.hparams.dna_reinject_template_len
                              if getattr(self.hparams, "dna_reinject_template_len", None) is not None
                              else self.hparams.dna_reinject_len),
            )

        elif self.hparams.dataset_type in ("task4_variant_effect_snv", "task5_variant_effect_non_snv"):
            dataset = load_bioR_tasks_config(self.hparams.dataset_type, self.hparams.cache_dir)
            dataset = dataset.map(clean_variant_effect_non_snv_example)
            cleaned_dataset = dataset.map(clean_variant_effect_example)
            dataset = dataset.rename_column("mutated_sequence", "variant_sequence")

            labels = []
            for split, data in cleaned_dataset.items():
                labels.extend(data["answer"])
            self.labels = sorted(list(set(labels)))

            train_dataset = dataset["train"]

            # Strip disease names so answers are just "benign"/"pathogenic" — prevents
            # the model from learning to classify via disease name format rather than DNA.
            train_dataset = train_dataset.map(clean_variant_effect_example)

            # Undersample benign to match pathogenic count for a balanced 1:1 dataset.
            pathogenic = train_dataset.filter(lambda x: x["cleaned_pathogenicity"] == "pathogenic")
            benign = train_dataset.filter(lambda x: x["cleaned_pathogenicity"] == "benign")
            n_pathogenic = len(pathogenic)
            benign = benign.shuffle(seed=42).select(range(min(n_pathogenic, len(benign))))
            train_dataset = concatenate_datasets([benign, pathogenic]).shuffle(seed=42)
            print(f"[balanced] benign={len(benign)}, pathogenic={len(pathogenic)} -> total={len(train_dataset)}")

            if self.hparams.truncate_dna_per_side:
                train_dataset = train_dataset.map(
                    truncate_dna, fn_kwargs={"truncate_dna_per_side": self.hparams.truncate_dna_per_side}
                )
            train_dataset = train_dataset.map(get_format_variant_effect_function(self.hparams.model_type))

            processor = DLProcessor(
                tokenizer=self.model.text_tokenizer,
                dna_tokenizer=self.model.dna_tokenizer,
            )

            collate_fn = partial(
                qwen_dna_collate_fn,
                processor=processor,
                max_length_text=self.max_length_text,
                max_length_dna=self.max_length_dna,
                return_answer_in_batch=self.return_answer_in_batch,
                dna_fusion_mode=self.hparams.dna_fusion_mode,
                dna_reinject_len=(self.hparams.dna_reinject_template_len
                              if getattr(self.hparams, "dna_reinject_template_len", None) is not None
                              else self.hparams.dna_reinject_len),
            )

        elif self.hparams.dataset_type == "clinvar_independent":
            # Local ClinVar parquets (train/val paths given on the command line); ClinVar is
            # used only as the label source. Same schema as variant_effect_coding, so the same
            # formatting function is used.
            from datasets import load_dataset as hf_load_dataset
            dataset = hf_load_dataset(
                "parquet",
                data_files={
                    "train": self.hparams.clinvar_independent_train_path,
                    "val": self.hparams.clinvar_independent_val_path,
                },
            )
            cleaned_dataset = dataset.map(clean_variant_effect_example)

            labels = []
            for split, data in cleaned_dataset.items():
                labels.extend(data["answer"])
            self.labels = sorted(list(set(labels)))

            train_dataset = dataset["train"]

            if self.hparams.truncate_dna_per_side:
                train_dataset = train_dataset.map(
                    truncate_dna, fn_kwargs={"truncate_dna_per_side": self.hparams.truncate_dna_per_side}
                )
            train_dataset = train_dataset.map(get_format_clinvar_variant_effect_function(self.hparams.model_type))

            processor = DLProcessor(
                tokenizer=self.model.text_tokenizer,
                dna_tokenizer=self.model.dna_tokenizer,
            )

            collate_fn = partial(
                qwen_dna_collate_fn,
                processor=processor,
                max_length_text=self.max_length_text,
                max_length_dna=self.max_length_dna,
                return_answer_in_batch=self.return_answer_in_batch,
                dna_fusion_mode=self.hparams.dna_fusion_mode,
                dna_reinject_len=(self.hparams.dna_reinject_template_len
                              if getattr(self.hparams, "dna_reinject_template_len", None) is not None
                              else self.hparams.dna_reinject_len),
            )

        elif self.hparams.dataset_type == "clinvar_independent_reasoning":
            # As clinvar_independent, but the training parquet has a "reasoning" column (the
            # teacher traces, merged by clinvar/build_reasoning_dataset.py). Traces exist only
            # for training rows; rows without one are formatted with the plain "Answer: X" target.
            from datasets import load_dataset as hf_load_dataset
            dataset = hf_load_dataset(
                "parquet",
                data_files={
                    "train": self.hparams.clinvar_independent_train_path,
                    "val": self.hparams.clinvar_independent_val_path,
                },
            )
            cleaned_dataset = dataset.map(clean_variant_effect_example)

            labels = []
            for split, data in cleaned_dataset.items():
                labels.extend(data["answer"])
            self.labels = sorted(list(set(labels)))

            train_dataset = dataset["train"]

            if self.hparams.truncate_dna_per_side:
                train_dataset = train_dataset.map(
                    truncate_dna, fn_kwargs={"truncate_dna_per_side": self.hparams.truncate_dna_per_side}
                )
            format_fn = get_format_clinvar_reasoning_function(self.hparams.model_type)
            if self.hparams.include_dna_local_window:
                format_fn = partial(format_fn, include_local_window=True)
            train_dataset = train_dataset.map(format_fn)

            processor = DLProcessor(
                tokenizer=self.model.text_tokenizer,
                dna_tokenizer=self.model.dna_tokenizer,
            )

            collate_fn = partial(
                qwen_dna_collate_fn,
                processor=processor,
                max_length_text=self.max_length_text,
                max_length_dna=self.max_length_dna,
                return_answer_in_batch=self.return_answer_in_batch,
                dna_fusion_mode=self.hparams.dna_fusion_mode,
                dna_reinject_len=(self.hparams.dna_reinject_template_len
                              if getattr(self.hparams, "dna_reinject_template_len", None) is not None
                              else self.hparams.dna_reinject_len),
            )

        else:
            raise ValueError(f"Unknown dataset type: {self.hparams.dataset_type}")

        return DataLoader(
            train_dataset,
            batch_size=self.hparams.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=self.hparams.num_workers,
            persistent_workers=False,
            pin_memory=False,
        )

    def val_dataloader(self) -> DataLoader:
        """Create and return the validation DataLoader."""

        if self.hparams.dataset_type == "kegg":
            dataset = self._load_kegg_dataset()
            dataset = dataset.map(get_format_kegg_function(self.hparams.model_type))

            if self.hparams.merge_val_test_set:
                val_dataset = concatenate_datasets([dataset["test"], dataset["val"]])
            else:
                val_dataset = dataset["val"]

            labels = []
            for split, data in dataset.items():
                labels.extend(data["answer"])
            self.labels = sorted(list(set(labels)))

            if self.hparams.truncate_dna_per_side:
                val_dataset = val_dataset.map(
                    truncate_dna, fn_kwargs={"truncate_dna_per_side": self.hparams.truncate_dna_per_side}
                )

        elif self.hparams.dataset_type == "variant_effect_coding":
            from datasets import load_dataset as hf_load_dataset
            dataset = hf_load_dataset(self.hparams.variant_effect_coding_data_dir_huggingface)
            if self.hparams.canonicalize_variant_effect_question:
                dataset = dataset.map(canonicalize_variant_effect_question)
            cleaned_dataset = dataset.map(clean_variant_effect_example)
            dataset = dataset.map(get_format_variant_effect_function(self.hparams.model_type))

            labels = []
            for split, data in cleaned_dataset.items():
                labels.extend(data["answer"])
            self.labels = sorted(list(set(labels)))

            train_val_split = dataset["train"].train_test_split(test_size=0.05, seed=42)
            val_dataset = train_val_split["test"]

            if self.hparams.truncate_dna_per_side:
                val_dataset = val_dataset.map(
                    truncate_dna, fn_kwargs={"truncate_dna_per_side": self.hparams.truncate_dna_per_side}
                )

        elif self.hparams.dataset_type == "variant_effect_non_snv":
            from datasets import load_dataset as hf_load_dataset
            dataset = hf_load_dataset(self.hparams.variant_effect_non_snv_data_dir_huggingface)
            cleaned_dataset = dataset.map(clean_variant_effect_example)
            dataset = dataset.map(clean_variant_effect_non_snv_example)

            labels = []
            for split, data in cleaned_dataset.items():
                labels.extend(data["answer"])
            self.labels = sorted(list(set(labels)))

            dataset = dataset.rename_column("mutated_sequence", "variant_sequence")
            val_dataset = dataset["test"]

            if self.hparams.truncate_dna_per_side:
                val_dataset = val_dataset.map(
                    truncate_dna, fn_kwargs={"truncate_dna_per_side": self.hparams.truncate_dna_per_side}
                )
            val_dataset = val_dataset.map(get_format_variant_effect_function(self.hparams.model_type))

        elif self.hparams.dataset_type in ("task4_variant_effect_snv", "task5_variant_effect_non_snv"):
            dataset = load_bioR_tasks_config(self.hparams.dataset_type, self.hparams.cache_dir)
            dataset = dataset.map(clean_variant_effect_non_snv_example)
            cleaned_dataset = dataset.map(clean_variant_effect_example)
            dataset = dataset.rename_column("mutated_sequence", "variant_sequence")

            labels = []
            for split, data in cleaned_dataset.items():
                labels.extend(data["answer"])
            self.labels = sorted(list(set(labels)))

            val_dataset = dataset["test"]

            if self.hparams.truncate_dna_per_side:
                val_dataset = val_dataset.map(
                    truncate_dna, fn_kwargs={"truncate_dna_per_side": self.hparams.truncate_dna_per_side}
                )
            val_dataset = val_dataset.map(get_format_variant_effect_function(self.hparams.model_type))

        elif self.hparams.dataset_type in ("clinvar_independent", "clinvar_independent_reasoning"):
            # Validation rows have no traces, so they are formatted with the plain "Answer: X"
            # target for both dataset types.
            from datasets import load_dataset as hf_load_dataset
            dataset = hf_load_dataset(
                "parquet",
                data_files={
                    "train": self.hparams.clinvar_independent_train_path,
                    "val": self.hparams.clinvar_independent_val_path,
                },
            )
            cleaned_dataset = dataset.map(clean_variant_effect_example)

            labels = []
            for split, data in cleaned_dataset.items():
                labels.extend(data["answer"])
            self.labels = sorted(list(set(labels)))

            val_dataset = dataset["val"]

            if self.hparams.truncate_dna_per_side:
                val_dataset = val_dataset.map(
                    truncate_dna, fn_kwargs={"truncate_dna_per_side": self.hparams.truncate_dna_per_side}
                )
            format_fn = get_format_clinvar_variant_effect_function(self.hparams.model_type)
            if self.hparams.include_dna_local_window:
                format_fn = partial(format_fn, include_local_window=True)
            val_dataset = val_dataset.map(format_fn)

        else:
            raise ValueError(f"Unknown dataset type: {self.hparams.dataset_type}")

        processor = DLProcessor(
            tokenizer=self.model.text_tokenizer,
            dna_tokenizer=self.model.dna_tokenizer,
        )

        collate_fn = partial(
            qwen_dna_collate_fn,
            processor=processor,
            max_length_text=self.max_length_text,
            max_length_dna=self.max_length_dna,
            return_answer_in_batch=self.return_answer_in_batch,
            dna_fusion_mode=self.hparams.dna_fusion_mode,
            dna_reinject_len=(self.hparams.dna_reinject_template_len
                              if getattr(self.hparams, "dna_reinject_template_len", None) is not None
                              else self.hparams.dna_reinject_len),
        )

        return DataLoader(
            val_dataset,
            batch_size=self.hparams.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=self.hparams.num_workers,
            persistent_workers=False,
            pin_memory=False,
        )

    def test_dataloader(self) -> DataLoader:
        return self.val_dataloader()

    def on_test_epoch_end(self):
        """
        Called at the end of test epoch to generate text for all test examples
        and calculate accuracy, precision, recall, and F1 score.
        """
        wandb_logger = self.logger.experiment
        final_step = self.global_step

        self.model.eval()

        test_dataloader = self.test_dataloader()
        total_batches = len(test_dataloader)

        neg_label = self.labels[0]
        pos_label = self.labels[1]
        print(f"Using labels - Positive: '{pos_label}', Negative: '{neg_label}'")

        total_examples = 0
        true_positives = 0
        true_negatives = 0
        false_positives = 0
        false_negatives = 0
        generations = []

        for batch_idx, batch in enumerate(test_dataloader):
            if batch_idx % 100 == 0:
                print(f"Testing batch {batch_idx}/{total_batches}")

            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            answer = batch["answer"]
            dna_tokenized = batch.get("dna_tokenized")
            if dna_tokenized is not None:
                dna_tokenized = dna_tokenized.to(self.device)
            batch_idx_map = batch.get("batch_idx_map")

            assistant_start_marker = "<|im_start|>assistant\n"
            assistant_marker_tokens = self.tokenizer.encode(assistant_start_marker, add_special_tokens=False)
            marker_tensor = torch.tensor(assistant_marker_tokens, device=input_ids.device)
            marker_len = len(assistant_marker_tokens)
            im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")

            for example_idx in range(input_ids.size(0)):
                non_pad = (input_ids[example_idx] != self.tokenizer.pad_token_id).nonzero(as_tuple=True)[0]
                start_idx = non_pad[0].item() if len(non_pad) > 0 else 0

                assistant_pos = None
                for pos in range(start_idx, input_ids.size(1) - marker_len + 1):
                    if torch.all(input_ids[example_idx, pos:pos + marker_len] == marker_tensor):
                        assistant_pos = pos
                        break

                if assistant_pos is not None:
                    gen_input_ids = input_ids[example_idx:example_idx + 1, start_idx:assistant_pos + marker_len]
                    gen_attention_mask = attention_mask[example_idx:example_idx + 1, start_idx:assistant_pos + marker_len]

                    example_dna_data = None
                    example_batch_map = None

                    if dna_tokenized is not None and batch_idx_map is not None:
                        example_indices = [i for i, idx in enumerate(batch_idx_map) if idx == example_idx]

                        if example_indices:
                            example_dna_data = BatchEncoding({
                                "input_ids": dna_tokenized.input_ids[example_indices].to(self.device),
                                "attention_mask": dna_tokenized.attention_mask[example_indices].to(self.device),
                            })
                            example_batch_map = [0] * len(example_indices)

                    if getattr(self.model, "dna_reinject_len", 0) > 0:
                        with torch.no_grad():
                            stage1_new = self.model.generate(
                                input_ids=gen_input_ids,
                                attention_mask=gen_attention_mask,
                                dna_tokenized=example_dna_data,
                                batch_idx_map=example_batch_map,
                                max_new_tokens=800,
                                do_sample=False,
                                eos_token_id=[self._think_end_token_id, im_end_id],
                            )
                        ended_with_think = bool((stage1_new[0] == self._think_end_token_id).any())
                        if ended_with_think:
                            summary_ids = self.tokenizer.encode(
                                "\n\n" + "<|dna_summary_pad|>" * self.model.dna_reinject_len,
                                add_special_tokens=False,
                            )
                            summary_tensor = torch.tensor([summary_ids], device=gen_input_ids.device)
                            stage2_input_ids = torch.cat([gen_input_ids, stage1_new, summary_tensor], dim=1)
                            stage2_attention_mask = torch.ones_like(stage2_input_ids)
                            remaining_budget = max(800 - stage1_new.shape[1] - summary_tensor.shape[1], 50)
                            with torch.no_grad():
                                stage2_new = self.model.generate(
                                    input_ids=stage2_input_ids,
                                    attention_mask=stage2_attention_mask,
                                    dna_tokenized=example_dna_data,
                                    batch_idx_map=example_batch_map,
                                    max_new_tokens=remaining_budget,
                                    do_sample=False,
                                )
                            generated = torch.cat([stage1_new, summary_tensor, stage2_new], dim=1)
                        else:
                            generated = stage1_new
                    else:
                        with torch.no_grad():
                            generated = self.model.generate(
                                input_ids=gen_input_ids,
                                attention_mask=gen_attention_mask,
                                dna_tokenized=example_dna_data,
                                batch_idx_map=example_batch_map,
                                max_new_tokens=800,
                                do_sample=False,
                            )

                    user_input = self.tokenizer.decode(gen_input_ids[0], skip_special_tokens=False).strip()
                    generation = self.tokenizer.decode(generated[0], skip_special_tokens=False).strip()

                    ground_truth = answer[example_idx]
                    if ";" in ground_truth:
                        ground_truth = ground_truth.split(";")[0]

                    is_positive_example = ground_truth.lower() == pos_label.lower()
                    is_negative_example = ground_truth.lower() == neg_label.lower()

                    generation_contains_ground_truth = ground_truth.lower() in generation.lower()

                    total_examples += 1

                    if is_positive_example and generation_contains_ground_truth:
                        true_positives += 1
                    elif is_positive_example and not generation_contains_ground_truth:
                        false_negatives += 1
                    elif is_negative_example and generation_contains_ground_truth:
                        true_negatives += 1
                    elif is_negative_example and not generation_contains_ground_truth:
                        false_positives += 1

                    prediction_category = (
                        "TP" if is_positive_example and generation_contains_ground_truth else
                        "FN" if is_positive_example and not generation_contains_ground_truth else
                        "TN" if is_negative_example and generation_contains_ground_truth else
                        "FP"
                    )

                    generations.append({
                        "batch_idx": batch_idx,
                        "example_idx": example_idx,
                        "user_input": user_input,
                        "generation": generation,
                        "ground_truth": ground_truth,
                        "contains_ground_truth": generation_contains_ground_truth,
                        "is_positive_example": is_positive_example,
                        "prediction_category": prediction_category
                    })

                    torch.cuda.empty_cache()
                    gc.collect()

        accuracy = (true_positives + true_negatives) / max(total_examples, 1)
        precision = true_positives / max(true_positives + false_positives, 1)
        recall = true_positives / max(true_positives + false_negatives, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-8)

        summary = (
            f"Test Results Summary:\n"
            f"Total examples: {total_examples}\n"
            f"Accuracy: {accuracy:.4f}\n"
            f"Precision: {precision:.4f}\n"
            f"Recall: {recall:.4f}\n"
            f"F1 Score: {f1:.4f}\n"
            f"TP: {true_positives}, FP: {false_positives}, TN: {true_negatives}, FN: {false_negatives}"
        )
        print(summary)

        wandb_logger.log({
            "test_accuracy": accuracy,
            "test_precision": precision,
            "test_recall": recall,
            "test_f1": f1,
            "true_positives": true_positives,
            "false_positives": false_positives,
            "true_negatives": true_negatives,
            "false_negatives": false_negatives,
            "total_examples_processed": total_examples,
            "positive_examples": true_positives + false_negatives,
            "negative_examples": true_negatives + false_positives,
            "positive_label": pos_label,
            "negative_label": neg_label,
            "test_summary": summary,
        })
        wandb_logger.summary.update({"test_accuracy": accuracy, "test_precision": precision,
                                     "test_recall": recall, "test_f1": f1})

        if generations:
            columns = [
                "batch_idx", "example_idx", "user_input", "generation",
                "ground_truth", "contains_ground_truth", "is_positive_example", "prediction_category"
            ]
            data = [[g.get(c, "") for c in columns] for g in generations]
            wandb_logger.log({
                f"test_generations_{time.strftime('%Y%m%d-%H%M%S')}": wandb.Table(columns=columns, data=data)
            })

        model_name = self.hparams.text_model_name.split('/')[-1]
        if self.hparams.ckpt_path:
            csv_path = os.path.join(
                os.path.dirname(self.hparams.ckpt_path) or ".",
                f"{time.strftime('%Y%m%d-%H%M%S')}-test_generations_{model_name}.csv"
            )
        else:
            csv_path = os.path.join(
                self.hparams.checkpoint_dir,
                f"{time.strftime('%Y%m%d-%H%M%S')}-test_generations_{model_name}.csv"
            )

        try:
            with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                if generations:
                    writer = csv.DictWriter(f, fieldnames=generations[0].keys())
                    writer.writeheader()
                    for g in generations:
                        writer.writerow(g)
                    print(f"Generations saved to {csv_path}")
        except Exception as e:
            print(f"Failed to save generations CSV: {e}")

        torch.cuda.empty_cache()
        gc.collect()

        return {
            "test_accuracy": accuracy,
            "test_precision": precision,
            "test_recall": recall,
            "test_f1": f1
        }


def main(args: ArgumentParser):
    """
    Main function to run the DNA-Text fine-tuning process.
    """
    pl.seed_everything(args.seed)
    torch.cuda.empty_cache()
    torch.set_float32_matmul_precision("medium")

    run_name = f"{args.wandb_project}-{args.dataset_type}-{args.text_model_name.split('/')[-1]}"
    wandb_run_name = args.wandb_run_name or run_name  # checkpoint naming keeps the legacy run_name
    if args.ckpt_path is None:
        args.checkpoint_dir = f"{args.checkpoint_dir}/{run_name}-{time.strftime('%Y%m%d-%H%M%S')}"

    model = DNALLMFineTuner(args)

    callbacks = [
        ModelCheckpoint(
            dirpath=args.checkpoint_dir,
            filename=f"{run_name}-" + "{epoch:02d}-{val_loss_epoch:.4f}",
            save_top_k=2,
            monitor="val_loss_epoch",
            mode="min",
            save_last=True,
        ),
        # Lightning 2.6 only refreshes last.ckpt when a top-k checkpoint is also saved, so keep
        # a rolling copy of the most recent weights regardless of validation loss (the final
        # checkpoint used for every model in the paper).
        ModelCheckpoint(
            dirpath=args.checkpoint_dir,
            filename=f"{run_name}-latest-" + "{epoch:02d}-{step}",
            save_top_k=1,
            monitor="step",
            mode="max",
        ),
        LearningRateMonitor(logging_interval="step"),
    ]
    if args.projection_save_dir:
        callbacks.append(ProjectionSaveCallback(args.projection_save_dir))

    is_resuming = args.ckpt_path is not None
    logger = _CleanWandbLogger(
        project=args.wandb_project,
        entity=args.wandb_entity,
        save_dir=args.log_dir,
        name=wandb_run_name,
        group=args.wandb_group,
        tags=args.wandb_tags.split(",") if args.wandb_tags else None,
        resume="allow" if is_resuming else None,
    )

    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator="gpu",
        devices=args.num_gpus,
        strategy=(
            "ddp"
            if args.strategy == "ddp"
            else DeepSpeedStrategy(stage=2, offload_optimizer=False, allgather_bucket_size=5e8, reduce_bucket_size=5e8)
        ),
        precision="bf16-mixed",
        callbacks=callbacks,
        logger=logger,
        deterministic=False,
        enable_checkpointing=True,
        enable_progress_bar=True,
        enable_model_summary=True,
        log_every_n_steps=5,
        accumulate_grad_batches=args.gradient_accumulation_steps,
        gradient_clip_val=1.0,
        val_check_interval=1 / 3,
    )

    trainer.fit(model, ckpt_path=args.ckpt_path)
    if not args.skip_test:
        trainer.test(model, ckpt_path=args.ckpt_path if args.ckpt_path else "best")


if __name__ == "__main__":
    parser = ArgumentParser()

    # Model configuration
    parser.add_argument("--model_type", type=str, choices=["llm", "dna-llm"], default="dna-llm")
    parser.add_argument("--text_model_name", type=str, default="Qwen/Qwen3-1.7B")
    parser.add_argument("--dna_model_name", type=str, default="InstaDeepAI/nucleotide-transformer-v2-500m-multi-species")
    parser.add_argument("--text_model_finetune", action="store_true", default=True)
    parser.add_argument("--no_text_model_finetune", dest="text_model_finetune", action="store_false")
    parser.add_argument("--dna_model_finetune", action="store_true", default=False)
    parser.add_argument("--dna_is_evo2", action="store_true", default=False)
    parser.add_argument("--dna_embedding_layer", type=str, default=None)

    # Training parameters
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_epochs", type=int, default=5)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--max_length_dna", type=int, default=1024)
    parser.add_argument("--max_length_text", type=int, default=1024)
    parser.add_argument("--truncate_dna_per_side", type=int, default=1024)
    # boolean flag
    parser.add_argument("--return_answer_in_batch", action="store_true", default=False)
    parser.add_argument("--oversample_pathogenic", type=int, default=1,
                        help="Repeat pathogenic training examples this many times (default 1 = no oversampling)")
    parser.add_argument(
        "--skip_test", action="store_true", default=False,
        help="Skip the post-training trainer.test() generation pass (slow, single-example HF generation over the validation set); evaluate with clinvar/eval_clinvar_independent_vllm.py instead.",
    )

    # LoRA parameters
    parser.add_argument("--lora_rank", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--projection_lr_mult", type=float, default=1.0,
                        help="Multiplier applied to learning_rate for the DNA projection layer. "
                             "Set >1 (e.g. 20) to give the projection a head start over LoRA.")
    parser.add_argument("--cross_attn_lr_mult", type=float, default=1.0,
                        help="dna_fusion_mode='cross_attention' only: multiplier applied to learning_rate for the adapter's content projections (xattn_q/k/v/o).")
    parser.add_argument("--cross_attn_gate_lr_mult", type=float, default=1.0,
                        help="dna_fusion_mode='cross_attention' only: multiplier applied to learning_rate for the xattn_gate parameters. The gate starts nearly closed (bias -4), so it may need a larger step size than the other weights (e.g. 10-50).")
    parser.add_argument("--dna_contrastive_weight", type=float, default=0.0,
                        help="Weight of an optional contrastive DNA loss (not used in the paper): penalizes the model unless replacing its DNA embedding with another training example's (from a recent-example buffer) raises the answer loss by at least --dna_contrastive_margin. 0.0 (default) disables it. Training split only. Supported for dna_fusion_mode concat, delta and delta_full.")
    parser.add_argument("--dna_contrastive_margin", type=float, default=0.05,
                        help="Margin of the contrastive DNA loss: requires answer_loss(other DNA) >= answer_loss(own DNA) + margin, where answer_loss is the cross-entropy of the tokens after the final </think> (the 'Answer: X' span).")
    parser.add_argument("--dna_contrastive_buffer_size", type=int, default=8,
                        help="Number of recent training examples' DNA embeddings kept as candidate negatives for the contrastive DNA loss. A candidate is used only if its token count matches the current example's number of <|dna_pad|> slots.")
    parser.add_argument("--projection_init_path", type=str, default=None,
                        help="Path to a dna_projection.pt state dict to load before training (e.g. the projection of a previously trained model).")
    parser.add_argument("--projection_save_dir", type=str, default=None,
                        help="If set, save dna_projection.pt to this directory at the end of training.")

    # Infrastructure and paths
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--log_dir", type=str, default="logs")
    parser.add_argument("--cache_dir", type=str, default="/model-weights")
    parser.add_argument("--ckpt_path", type=str, default=None)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--num_gpus", type=int, default=1)
    parser.add_argument("--strategy", type=str, default="ddp")

    # Dataset configuration
    parser.add_argument("--dataset_type", type=str, choices=["kegg", "variant_effect_coding", "variant_effect_non_snv", "task4_variant_effect_snv", "task5_variant_effect_non_snv", "clinvar_independent", "clinvar_independent_reasoning"], default="kegg")
    parser.add_argument(
        "--include_dna_local_window", action="store_true", default=False,
        help="clinvar_independent(_reasoning) only: also feed a short (~256 bp) DNA window centered on the variant (reference_sequence_local/variant_sequence_local columns, from clinvar/fetch_dna_sequences.py --window 256) as two additional DNA inputs.",
    )
    parser.add_argument(
        "--dna_fusion_mode", type=str, choices=["concat", "delta", "delta_full", "cross_attention"], default="concat",
        help="'concat' (default; the two-part DNA input): reference and variant DNA embeddings back to back. 'delta': the variant block is replaced by the difference (variant - reference), computed before the projection. 'delta_full' (the three-part DNA input): reference, variant and difference blocks. 'cross_attention' (not used in the paper): no DNA in the input prefix; gated cross-attention adapters in some decoder layers attend to a reference/variant/difference memory (bioreason/models/cross_attention.py). See DNALLMModel.__init__ in bioreason/models/dna_llm.py.",
    )
    parser.add_argument(
        "--cross_attn_every_n_layers", type=int, default=4,
        help="dna_fusion_mode='cross_attention' only: insert one gated cross-attention "
             "adapter every N decoder layers (0-indexed layers N-1, 2N-1, ...).",
    )
    parser.add_argument(
        "--cross_attn_heads", type=int, default=8,
        help="dna_fusion_mode='cross_attention' only: attention heads per adapter.",
    )
    parser.add_argument(
        "--dna_reinject_len", type=int, default=0,
        help="0 (default; used for every model in the paper) disables this. When > 0, the chat template inserts K <|dna_summary_pad|> tokens after </think>, before the answer, and they are filled with a K-chunk mean-pooled summary of the example's DNA embedding. Not supported for dna_fusion_mode='cross_attention'.",
    )
    parser.add_argument(
        "--dna_reinject_template_len", type=int, default=None,
        help="Number of <|dna_summary_pad|> tokens the chat template inserts after </think>; default None = --dna_reinject_len. Set to 0 to place all <|dna_summary_pad|> tokens in the 'reasoning' text instead; the pooled chunks are assigned to them in order.",
    )
    parser.add_argument("--use_qwen_dna_collate_fn", action="store_true", default=True)
    # boolean flag
    parser.add_argument("--merge_val_test_set", action="store_true", default=False)
    # Local parquet directory for KEGG (see fetch_kegg_dataset.py)
    parser.add_argument("--kegg_data_dir_local", type=str, default=None,
                        help="Path to local KEGG parquet files downloaded via hf_hub_download. "
                             "If set, this takes priority over --kegg_data_dir_huggingface.")
    parser.add_argument("--kegg_data_dir_huggingface", type=str, default="wanglab/kegg")
    parser.add_argument("--variant_effect_coding_data_dir_huggingface", type=str, default="wanglab/variant_effect_coding")
    parser.add_argument("--canonicalize_variant_effect_question", action="store_true", default=False,
                        help="Replace variant_effect_coding's templated question with one fixed wording (the dataset's benign and pathogenic question templates differ, so the template alone reveals the label).")
    parser.add_argument("--variant_effect_non_snv_data_dir_huggingface", type=str, default="wanglab/variant_effect_non_snv")
    parser.add_argument("--clinvar_independent_train_path", type=str,
                        default="outputs/clinvar_labels/dna_llm_dataset/train.parquet",
                        help="Local ClinVar training parquet (ClinVar used only as the label source).")
    parser.add_argument("--clinvar_independent_val_path", type=str,
                        default="outputs/clinvar_labels/dna_llm_dataset/val.parquet")

    # Logging and monitoring
    parser.add_argument("--wandb_project", type=str, default="nt-500m-qwen3-1.7b-finetune")
    parser.add_argument("--wandb_entity", type=str)
    parser.add_argument("--wandb_run_name", type=str, default=None,
                        help="Unique, descriptive wandb run name (default: legacy project-dataset-model name, identical across runs).")
    parser.add_argument("--wandb_group", type=str, default=None, help="wandb group, e.g. one per teacher/corpus.")
    parser.add_argument("--wandb_tags", type=str, default=None, help="Comma-separated wandb tags.")

    args = parser.parse_args()

    main(args)
