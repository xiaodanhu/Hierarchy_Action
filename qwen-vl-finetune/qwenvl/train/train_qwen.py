# Adopted from https://github.com/lm-sys/FastChat. Below is the original copyright:
# Adopted from tatsu-lab@stanford_alpaca. Below is the original copyright:
#    Copyright 2023 Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

import os
# Suppress FFmpeg/libav warnings before any other imports
os.environ["FFREPORT"] = "file=/dev/null:level=quiet"
os.environ["LIBAV_LOG_LEVEL"] = "quiet"
os.environment["AV_LOG_FORCE_NOCOLOR"] = "1"

import json
import logging
import pathlib
import torch
import transformers
import sys
import warnings
from pathlib import Path

# Suppress H.264 decoder warnings
warnings.filterwarnings("ignore", message=".*mmco.*")
warnings.filterwarnings("ignore", message=".*h264.*")

# Set av logging level before any video processing
try:
    import av
    av.logging.set_level(av.logging.ERROR)
except ImportError:
    pass

project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from trainer import replace_qwen2_vl_attention_class

from transformers import (
    Qwen2VLForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMoeForConditionalGeneration
)
from qwenvl.data.data_processor import make_supervised_data_module
from qwenvl.train.argument import (
    ModelArguments,
    DataArguments,
    TrainingArguments,
)
from transformers import AutoProcessor, Trainer, TrainerCallback

local_rank = None


class SaveConfigCallback(TrainerCallback):
    """Callback to save tokenizer, training config, and processor config to checkpoint directories."""

    def __init__(self, tokenizer, processor, model_args, data_args):
        self.tokenizer = tokenizer
        self.processor = processor
        self.model_args = model_args
        self.data_args = data_args

    def on_save(self, args, state, control, **kwargs):
        """Save tokenizer, training config, and processor config whenever a checkpoint is saved."""
        if args.should_save:
            # Get the checkpoint directory that was just created
            checkpoint_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
            if os.path.isdir(checkpoint_dir):
                # Save processor config FIRST (this may write tokenizer files)
                self.processor.save_pretrained(checkpoint_dir)

                # Save tokenizer AFTER processor to ensure added tokens are preserved
                # this overwrites any tokenizer files from processor.save_pretrained()
                self.tokenizer.save_pretrained(checkpoint_dir)

                # Save training config to checkpoint directory
                config_dict = {
                    "model_args": vars(self.model_args),
                    "data_args": vars(self.data_args),
                    "training_args": {k: v for k, v in vars(args).items() 
                                      if not k.startswith("_") and k not in ['local_rank', 'device']}
                }

                config_path = os.path.join(checkpoint_dir, "training_config.json")
                with open(config_path, "w") as f:
                    json.dump(config_dict, f, indent=2, default=str)
                
                if state.is_world_process_zero():
                    print(f"Saved tokenizer (with {len(self.tokenizer)} tokens), processor and training config to {checkpoint_dir}")
        return control


def rank0_print(*args):
    if local_rank == 0:
        print(*args)


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str):
    """Collects the state dict and dump to disk."""

    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)  # noqa


def set_model(model_args, model):
    if model_args.tune_mm_vision:
        for n, p in model.visual.named_parameters():
            p.requires_grad = True
    else:
        for n, p in model.visual.named_parameters():
            p.requires_grad = False

    if model_args.tune_mm_mlp:
        for n, p in model.visual.merger.named_parameters():
            p.requires_grad = True
    else:
        for n, p in model.visual.merger.named_parameters():
            p.requires_grad = False

    if model_args.tune_mm_llm:
        for n, p in model.language_model.named_parameters():
            p.requires_grad = True
        model.lm_head.requires_grad = True
    else:
        for n, p in model.language_model.named_parameters():
            p.requires_grad = False
        model.lm_head.requires_grad = False


def train(attn_implementation="flash_attention_2"):
    global local_rank

    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments)
    )
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    local_rank = training_args.local_rank
    os.makedirs(training_args.output_dir, exist_ok=True)

    if "qwen3" in model_args.model_name_or_path.lower() and "a" in Path(model_args.model_name_or_path.rstrip("/")).name.lower():
        model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        data_args.model_type = "qwen3vl"
    elif "qwen3" in model_args.model_name_or_path.lower():
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        data_args.model_type = "qwen3vl"
    elif "qwen2.5" in model_args.model_name_or_path.lower():
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        data_args.model_type = "qwen2.5vl"
    else:
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        data_args.model_type = "qwen2vl"

    print(f'the initlized model is {model_args.model_name_or_path} the class is {model.__class__.__name__}')
    processor = AutoProcessor.from_pretrained(
        model_args.model_name_or_path,
    )

    if data_args.data_flatten or data_args.data_packing:
        replace_qwen2_vl_attention_class()
    model.config.use_cache = False

    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:

            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)

            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,
    )

    if training_args.lora_enable:
        from peft import LoraConfig, get_peft_model, TaskType
        print("LoRA enabled")

        for p in model.parameters():
            p.requires_grad = False

        lora_config = LoraConfig(
            r=training_args.lora_r or 64,
            lora_alpha=training_args.lora_alpha or 128,
            lora_dropout=training_args.lora_dropout or 0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # Qwen 的 attention 线性层
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(model, lora_config)
    else:
        set_model(model_args, model)

        if torch.distributed.get_rank() == 0:
            model.visual.print_trainable_parameters()
            model.model.print_trainable_parameters()
    
    # Add dataset-specific special tokens BEFORE model wrapping
    dataset_name = data_args.dataset_use.lower()
    if "finegym" in dataset_name:
        # FineGym: Add activity, phrase, and action tokens
        rank0_print("\n" + "="*80)
        rank0_print("Adding FineGym special tokens")
        rank0_print("="*80)

        # Define FineGym special tokens (must match annotation format: <a0>, <p00>, <c00>)
        activity_tokens = [f"<a{i}>" for i in range(4)]  # 4 activities: <a0>, <a1>, <a2>, <a3>
        phrase_tokens = [f"<p{i:02d}>" for i in range(14)] # 14 phrases: <p00>, <p01>, ..., <p13>
        action_tokens = [f"<c{i:02d}>" for i in range(99)]  # 99 actions: <c00>, <c01>, ..., <c98>

        new_tokens = activity_tokens + phrase_tokens + action_tokens
        rank0_print(f"Adding {len(new_tokens)} new tokens ({len(activity_tokens)} activities, {len(phrase_tokens)} phrases, {len(action_tokens)} actions)")

        num_added = tokenizer.add_tokens(new_tokens, special_tokens=False)
        rank0_print(f"Added {num_added} new tokens")

        if num_added > 0:
            # Resize model embeddings
            model.resize_token_embeddings(len(tokenizer))
            rank0_print(f"Resized model embeddings to {len(tokenizer)}")

            # Smart initialization: use semantic word embeddings
            input_embeddings = model.get_input_embeddings().weight.data
            output_embeddings = model.get_output_embeddings().weight.data

            # Get embedding of semantic anchor word "action"
            try:
                action_word_ids = tokenizer.encode("action", add_special_tokens=False)
                if action_word_ids:
                    action_word_id = action_word_ids[0]
                    action_embedding = input_embeddings[action_word_id]
                    action_output_embedding = output_embeddings[action_word_id]

                    # Initialize new tokens with action embedding
                    for i in range(num_added):
                        new_token_index = len(tokenizer) - num_added + i
                        input_embeddings[new_token_index] = action_embedding
                        output_embeddings[new_token_index] = action_output_embedding
                    
                    rank0_print(f"Initialized {num_added} new tokens embeddings from semantic word 'action'")
                else:
                    # Fallback to average if "action" token not found
                    input_embeddings_avg = input_embeddings[:num_added].mean(dim=0, keepdim=True)
                    output_embeddings_avg = output_embeddings[:num_added].mean(dim=0, keepdim=True)
                    input_embeddings[-num_added:] = input_embeddings_avg
                    output_embeddings[-num_added:] = output_embeddings_avg
                    rank0_print(f"Initialized new tokens embeddings with average (fallback)")
            except Exception as e:
                # Fallback to average initialization
                rank0_print(f"Warning: Could not use semantic initialization ({e}), using average")
                input_embeddings_avg = input_embeddings[:num_added].mean(dim=0, keepdim=True)
                output_embeddings_avg = output_embeddings[:num_added].mean(dim=0, keepdim=True)
                input_embeddings[-num_added:] = input_embeddings_avg
                output_embeddings[-num_added:] = output_embeddings_avg
                rank0_print(f"Initialized new tokens embeddings with average (fallback)")
        rank0_print("="*80 + "\n")
        
    data_module = make_supervised_data_module(processor, data_args=data_args)

    # Create callback to save tokenizer, processor, and training config with each checkpoint
    save_config_callback = SaveConfigCallback(tokenizer, processor, model_args, data_args)

    trainer = Trainer(
        model=model, 
        processing_class=tokenizer, 
        args=training_args, 
        callbacks=[save_config_callback],
        **data_module
    )

    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        logging.info("checkpoint found, resume training")
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    trainer.save_state()

    model.config.use_cache = True

    safe_save_model_for_hf_trainer(trainer=trainer, output_dir=training_args.output_dir)
    
    # Save processor and tokenizer to output directory
    # Save processor FIRST, then tokenizer to ensure added tokens are preserved
    processor.save_pretrained(training_args.output_dir)
    tokenizer.save_pretrained(training_args.output_dir) # Overwrites processor's tokenizer file

    # Save training config to output directory
    config_dict = {
        "model_args": vars(model_args),
        "data_args": vars(data_args),
        "training_args": {k: v for k, v in vars(training_args).items() 
                          if not k.startswith("_") and k not in ['local_rank', 'device']}
    }
    config_path = os.path.join(training_args.output_dir, "training_config.json")
    with open(config_path, "w") as f:
        json.dump(config_dict, f, indent=2, default=str)
    
    rank0_print(f"Saved tokenizer, processor and training config to {training_args.output_dir}")


if __name__ == "__main__":
    train(attn_implementation="flash_attention_2")
