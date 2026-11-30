import os

BIOREASON_WORK = os.environ.get("BIOREASON_WORK", "work")

from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    Qwen2VLForConditionalGeneration,
    AutoProcessor,
)
from typing import Dict, Any, Union, List, Optional, Callable, Type
from trl.data_utils import maybe_apply_chat_template
import torch

import os
import re

from bioreason.dna_modules.dna_module import DNABaseModule
from bioreason.models.dna_llm import DNALLMModel
from bioreason.models.dl.processing_dl import DLProcessor


class NucleotideDNAModule(DNABaseModule):
    """
    DNA module implementation for NucleotideTransformer-based models.

    This module provides the interface between DNA-LLM models and the training
    infrastructure, handling model loading, processing setup, and reward functions.
    """

    def __init__(self):
        """Initialize the NucleotideDNAModule."""
        super().__init__()

    def post_model_init(self, model: Any, processing_class: Any) -> None:
        """
        Perform any post-initialization setup on the model.

        Args:
            model: The initialized model
            processing_class: The processor for the model
        """
        # No post-init needed for this implementation
        pass

    def get_processing_class(self) -> Type:
        """
        Get the processing class to use with this DNA-LLM model.

        Returns:
            The processing class
        """
        return DLProcessor

    def get_dnallm_modules_keywords(self) -> List[str]:
        """
        Get keywords to identify DNA-specific modules in the model.

        Used to exclude DNA modules from LoRA adaptation during training.

        Returns:
            List of keywords that identify DNA modules
        """
        return ["dna"]

    def get_custom_multimodal_keywords(self) -> List[str]:
        """
        Get keywords for multimodal inputs that should be passed to the model.

        Returns:
            List of input keywords for multimodal processing
        """
        return ["dna_tokenized", "batch_idx_map"]

    def get_non_generate_params(self) -> List[str]:
        """
        Get parameter names that should be excluded from generation.

        Returns:
            List of parameter names to exclude from generation calls
        """
        return ['answer', 'prompt']

    def get_custom_processing_keywords(self) -> List[tuple]:
        """
        Get custom processing keywords for the processor.

        Returns:
            List of (component, parameter) tuples for custom processing
        """
        return [("dna_tokenizer", "max_length")]

    def prepare_prompt(
        self,
        processing_class: Any,
        inputs: List[Dict[str, Union[torch.Tensor, Any]]],
        dna_reinject_len: int = 0,
    ) -> List[str]:
        """
        Prepare prompts from input examples.

        Args:
            processing_class: The processor to use
            inputs: List of input examples
            dna_reinject_len: number of <|dna_summary_pad|> tokens the chat template
                inserts before the answer span of reasoning examples (see CHAT_TEMPLATE in
                chat_template_dl.py). 0 (default) inserts none; all models in the paper use 0.

        Returns:
            List of prepared prompts
        """
        prompts_text = [
            maybe_apply_chat_template(
                example, processing_class, dna_reinject_len=dna_reinject_len
            )["prompt"]
            for example in inputs
        ]
        return prompts_text

    def prepare_model_inputs(
        self,
        processing_class: Any,
        model: Any,
        prompts_text: List[str],
        batch_dna_sequences: List[List[str]],
        return_tensors: str = "pt",
        padding: bool = True,
        padding_side: str = "left",
        add_special_tokens: bool = False,
    ) -> Dict[str, Any]:
        """
        Prepare inputs for the model.

        Args:
            processing_class: The processor to use
            model: The model to prepare inputs for
            prompts_text: List of text prompts
            batch_dna_sequences: List of lists of DNA sequences
            return_tensors: Return format for tensors
            padding: Whether to pad inputs
            padding_side: Side to pad on
            add_special_tokens: Whether to add special tokens

        Returns:
            Processed inputs for the model
        """
        # Handle DataParallel wrapped models by accessing the module attribute if needed
        max_length_text = model.max_length_text if not hasattr(model, 'module') else model.module.max_length_text
        max_length_dna = model.max_length_dna if not hasattr(model, 'module') else model.module.max_length_dna
        dna_fusion_mode = model.dna_fusion_mode if not hasattr(model, 'module') else model.module.dna_fusion_mode

        prompt_inputs = processing_class(
            text=prompts_text,
            batch_dna_sequences=batch_dna_sequences,
            return_tensors=return_tensors,
            padding=padding,
            padding_side=padding_side,
            add_special_tokens=add_special_tokens,
            max_length_text=max_length_text,
            max_length_dna=max_length_dna,
            dna_fusion_mode=dna_fusion_mode,
        )

        return prompt_inputs

    def is_embeds_input(self) -> bool:
        """
        Whether the model uses embeddings as input (instead of token IDs).

        Returns:
            Boolean indicating if the model takes embedding inputs
        """
        return True

    @staticmethod
    def get_question_template() -> str:
        """
        Get the template for formatting questions.

        Returns:
            String template for questions
        """
        return "{Question}"

    @staticmethod
    def _extract_xml_answer(text: str) -> str:
        answer = text.split("</think>")[-1]
        return answer.strip()

    @staticmethod
    def _extract_final_answer(text: str):
        """Returns the text after </think>, or None if the tag is absent.
        Use this instead of _extract_xml_answer when the check only makes sense
        on the final label (not on reasoning steps)."""
        if "</think>" not in text:
            return None
        return text.split("</think>")[-1].strip()

    # Reward functions
    @staticmethod
    def correctness_reward_func(prompts, completions, answer, **kwargs) -> List[float]:
        responses = [completion[0]['content'] for completion in completions]
        q = prompts[0][-1]['content']
        extracted_responses = [NucleotideDNAModule._extract_xml_answer(r) for r in responses]
        print('-'*20, f"Question:\n{q}", f"\nAnswer:\n{answer[0]}", f"\nResponse:\n{responses[0]}", f"\nExtracted:\n{extracted_responses[0]}")
        rewards = []
        for response, r, a in zip(responses, extracted_responses, answer):
            r_lower = r.lower().strip()
            a_lower = a.lower().strip()
            # Only apply the hedge filter when we can isolate the final label (after </think>).
            # If there's no </think>, "and"/"or" in reasoning would fire spuriously.
            has_think_tag = "</think>" in response
            if has_think_tag and re.search(r'\b(and|or)\b', r_lower):
                rewards.append(0.0)
            elif a_lower in r_lower:
                # GT is present — reward proportional to precision (penalise extra words)
                gt_words = len(a_lower.split())
                pred_words = len(r_lower.split())
                precision = gt_words / max(pred_words, 1)
                rewards.append(2.0 * precision)
            else:
                rewards.append(0.0)
        return rewards

    @staticmethod
    def anti_hedge_reward_func(completions, **kwargs) -> List[float]:
        """Penalise predictions that hedge by listing multiple diseases with 'and'/'or'.
        Only fires when </think> is present so we don't penalise 'and' in reasoning steps."""
        responses = [completion[0]['content'] for completion in completions]
        rewards = []
        for r in responses:
            final = NucleotideDNAModule._extract_final_answer(r)
            if final is None:
                rewards.append(0.0)  # no </think> — format rewards handle this
            elif re.search(r'\b(and|or)\b', final.lower()):
                rewards.append(-1.0)
            else:
                rewards.append(0.0)
        return rewards

    @staticmethod
    def anti_shotgun_reward_func(completions, **kwargs) -> List[float]:
        """Penalise predictions listing 3+ comma-separated alternatives (shotgun answers).
        Only fires when </think> is present so we don't penalise commas in reasoning steps."""
        responses = [completion[0]['content'] for completion in completions]
        rewards = []
        for r in responses:
            final = NucleotideDNAModule._extract_final_answer(r)
            if final is None:
                rewards.append(0.0)  # no </think> — format rewards handle this
            elif final.count(',') >= 2:
                rewards.append(-1.0)
            else:
                rewards.append(0.0)
        return rewards

    @staticmethod
    def concise_reward_func(completions, **kwargs) -> List[float]:
        responses = [completion[0]['content'] for completion in completions]
        extracted_responses = [NucleotideDNAModule._extract_xml_answer(r) for r in responses]
        return [0.5 if len(r.split(' ')) <= 10 else 0.0 for r in extracted_responses]

    @staticmethod
    def vep_binary_reward_func(prompts, completions, answer, **kwargs) -> List[float]:
        """Reward 1.0 for correct pathogenic/benign prediction, regardless of disease name.
        Gives partial learning signal when the model gets the binary class right but
        names the wrong disease."""
        responses = [completion[0]['content'] for completion in completions]
        extracted = [NucleotideDNAModule._extract_xml_answer(r) for r in responses]
        rewards = []
        for r, a in zip(extracted, answer):
            r_l = r.lower()
            a_l = a.lower()
            gt_binary = "pathogenic" if "pathogenic" in a_l else "benign"
            pred_binary = (
                "pathogenic" if "pathogenic" in r_l else
                "benign" if "benign" in r_l else
                ""
            )
            rewards.append(1.0 if pred_binary == gt_binary else 0.0)
        return rewards

    @staticmethod
    def vep_disease_reward_func(prompts, completions, answer, **kwargs) -> List[float]:
        """For pathogenic examples: +1.0 bonus if disease name is present in output.
        Returns 0.0 for benign examples (no disease to name)."""
        responses = [completion[0]['content'] for completion in completions]
        extracted = [NucleotideDNAModule._extract_xml_answer(r) for r in responses]
        rewards = []
        for r, a in zip(extracted, answer):
            a_l = a.lower().strip()
            if ";" not in a_l:
                # benign — no disease name expected
                rewards.append(0.0)
                continue
            disease = a_l.split(";", 1)[1].strip()
            rewards.append(1.0 if disease and disease in r.lower() else 0.0)
        return rewards

    _tabular_reference_cache: Dict[str, int] = None

    @classmethod
    def _load_tabular_reference_lookup(cls) -> Dict[str, int]:
        """Load and cache variation_id -> ref_correct (0/1): whether a reference classifier trained on the
                prompt's text evidence alone classified the variant correctly (used by dna_integration_reward_func).
        """
        if cls._tabular_reference_cache is not None:
            return cls._tabular_reference_cache
        import csv
        path = os.environ.get(
            "CLINVAR_TABULAR_REFERENCE_PATH",
            f"{BIOREASON_WORK}/outputs/clinvar_labels/dna_llm_dataset/tabular_reference_predictions.tsv",
        )
        lookup = {}
        try:
            with open(path) as f:
                for row in csv.DictReader(f, delimiter="\t"):
                    ref_correct = int(row["ref_correct"])
                    if ref_correct in (0, 1):
                        lookup[row["variation_id"]] = ref_correct
        except FileNotFoundError:
            print(f"  [dna_integration_reward_func] WARNING: {path} not found -- "
                  "reward will be a no-op (always 0.0) until clinvar/export_tabular_reference.py is run.")
        cls._tabular_reference_cache = lookup
        return lookup

    @staticmethod
    def dna_integration_reward_func(prompts, completions, answer, variation_id=None, **kwargs) -> List[float]:
        """Bonus reward for a correct prediction on variants that the text-evidence reference classifier got
                wrong. Never negative, so it adds to the correctness rewards without changing them on other variants.
                Not used in the paper.
        """
        if variation_id is None:
            return [0.0] * len(completions)
        lookup = NucleotideDNAModule._load_tabular_reference_lookup()
        responses = [completion[0]['content'] for completion in completions]
        extracted = [NucleotideDNAModule._extract_xml_answer(r) for r in responses]
        rewards = []
        for r, a, vid in zip(extracted, answer, variation_id):
            pred_binary = (
                "pathogenic" if "pathogenic" in r.lower() else
                "benign" if "benign" in r.lower() else ""
            )
            model_correct = pred_binary == a.lower().strip()
            ref_correct = lookup.get(str(vid))
            rewards.append(1.0 if (model_correct and ref_correct == 0) else 0.0)
        return rewards

    @staticmethod
    def strict_format_reward_func(completions, **kwargs) -> List[float]:
        """Reward for the exact output format <think>...</think> followed by the answer. Uses re.DOTALL so the
                trace can span several lines, and allows the two newlines the chat template emits after </think>.
        """
        pattern = r"^<think>\n.*?\n</think>\n\n.+$"
        responses = [completion[0]["content"] for completion in completions]
        matches = [re.match(pattern, r, re.DOTALL) for r in responses]
        return [0.5 if match else 0.0 for match in matches]

    @staticmethod
    def soft_format_reward_func(completions, **kwargs) -> List[float]:
        """Reward for the output format, with looser whitespace than strict_format_reward_func (re.DOTALL)."""
        pattern = r"<think>.*?</think>\s*.*?"
        responses = [completion[0]["content"] for completion in completions]
        matches = [re.match(pattern, r, re.DOTALL) for r in responses]
        return [0.5 if match else 0.0 for match in matches]

    @staticmethod
    def xmlcount_reward_func(completions, **kwargs) -> List[float]:
        contents = [completion[0]["content"] for completion in completions]
        return [NucleotideDNAModule._count_xml(c) for c in contents]

    @staticmethod
    def _count_xml(text) -> float:
        count = 0.0
        if text.count("<think>\n") == 1:
            count += 0.125
        if text.count("\n</think>\n") == 1:
            count += 0.125
        return count

    @staticmethod
    def think_length_reward_func(completions, **kwargs) -> List[float]:
        """Reward that grows with the number of words inside <think> (capped), so a near-empty trace scores
                lower than a substantive one (xmlcount_reward_func checks only tag presence).
        """
        responses = [completion[0]["content"] for completion in completions]
        rewards = []
        for r in responses:
            if "<think>" not in r or "</think>" not in r:
                rewards.append(0.0)
                continue
            think_content = r.split("<think>", 1)[1].split("</think>", 1)[0].strip()
            n_words = len(think_content.split())
            rewards.append(min(n_words, 40) / 40 * 0.5)
        return rewards

    # ---- ClinVar DNA+evidence GRPO (jobs/sh_grpo_clinvar_json_evidence.sh) ----
    # The SFT reasoning models often answer, then start another trace and run into the length
    # cap. vep_binary reads the text after the LAST </think>, so these rewards score the FIRST
    # answer block instead.
    _FIRST_ANSWER_RE = re.compile(r"</think>\s*Answer:\s*(pathogenic|benign)", re.IGNORECASE)
    _CLEAN_STOP_RE = re.compile(r"^<think>\n.+?\n</think>\n\nAnswer: (pathogenic|benign)\.?\s*$", re.DOTALL | re.IGNORECASE)

    @staticmethod
    def _first_answer(text: str) -> Optional[str]:
        m = NucleotideDNAModule._FIRST_ANSWER_RE.search(text)
        return m.group(1).lower() if m else None

    @staticmethod
    def first_answer_correct_reward_func(prompts, completions, answer, **kwargs) -> List[float]:
        responses = [completion[0]["content"] for completion in completions]
        return [1.0 if NucleotideDNAModule._first_answer(r) == a.strip().lower() else 0.0
                for r, a in zip(responses, answer)]

    @staticmethod
    def clean_stop_reward_func(completions, **kwargs) -> List[float]:
        """0.3: one trace, one answer, then stop (the SFT target format). 0.2: one trace and one answer
                followed by a summary paragraph. 0: another </think> or "Answer:" after the label (looping).
        """
        rewards = []
        for r in (completion[0]["content"] for completion in completions):
            if r.count("</think>") != 1 or r.count("Answer:") != 1 or NucleotideDNAModule._first_answer(r) is None:
                rewards.append(0.0)
            else:
                rewards.append(0.3 if NucleotideDNAModule._CLEAN_STOP_RE.match(r) else 0.2)
        return rewards

    @staticmethod
    def format_reward_rec(completions: List[Dict[str, Any]], **kwargs) -> List[float]:
        """
        Check if the Qwen model output matches a specific format.

        Args:
            completions: List of model completions
            **kwargs: Additional arguments

        Returns:
            List of reward scores (1.0 for match, 0.0 for no match)
        """
        import re
        import os
        from datetime import datetime

        # Pattern to match the expected output format
        pattern = r"<think>.*?</think>\s*<answer>.*?\{.*\[\d+,\s*\d+,\s*\d+,\s*\d+\].*\}.*?</answer>"
        completion_contents = [completion[0]["content"] for completion in completions]
        matches = [
            re.search(pattern, content, re.DOTALL) is not None
            for content in completion_contents
        ]

        # Log format results if in debug mode
        current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
        if os.getenv("DEBUG_MODE") == "true":
            log_path = os.getenv("LOG_PATH")
            with open(
                log_path.replace(".txt", "_format.txt"), "a", encoding="utf-8"
            ) as f:
                f.write(f"------------- {current_time} Format reward -------------\n")
                for content, match in zip(completion_contents, matches):
                    f.write(f"Content: {content}\n")
                    f.write(f"Has format: {bool(match)}\n")

        return [1.0 if match else 0.0 for match in matches]

    @staticmethod
    def select_reward_func(func: str, task_type: str) -> Callable:
        """
        Select the appropriate reward function based on function name and task type.

        Args:
            func: The type of reward function ('accuracy', 'format', etc.)
            task_type: The type of task ('rec', etc.)

        Returns:
            The reward function to use

        Raises:
            ValueError: If the function or task type is not supported
        """
        if func == "accuracy":
            match task_type:
                case "rec":
                    return NucleotideDNAModule.iou_reward
                case _:
                    raise ValueError(f"Unsupported reward function: {func}")
        elif func == "format":
            match task_type:
                case "rec":
                    return NucleotideDNAModule.format_reward_rec
                case _:
                    raise ValueError(f"Unsupported reward function: {func}")
        else:
            raise ValueError(f"Unsupported reward function: {func}")