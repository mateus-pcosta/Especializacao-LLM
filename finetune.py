import os
import json
import argparse
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, TaskType, get_peft_model
from trl import SFTTrainer


DEFAULT_MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
OUTPUT_DIR = "outputs/checkpoints"
ADAPTER_DIR = "outputs/adapter"

# Template de formatação para cada exemplo do dataset
PROMPT_TEMPLATE = (
    "<|system|>\nVocê é um assistente especialista em Ciência de Dados e Machine Learning.\n"
    "<|user|>\n{instruction}\n"
    "<|assistant|>\n{response}"
)


def build_bnb_config() -> BitsAndBytesConfig:
    # Quantização 4-bit NormalFloat com compute em float16
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )


def build_lora_config() -> LoraConfig:
    # r=64 define a dimensão das matrizes de baixo rank
    # lora_alpha=16 escala os novos pesos aprendidos
    # lora_dropout=0.1 previne overfitting
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=64,
        lora_alpha=16,
        lora_dropout=0.1,
        bias="none",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )


def build_training_args(output_dir: str, num_epochs: int, batch_size: int) -> TrainingArguments:
    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,
        gradient_checkpointing=True,
        optim="paged_adamw_32bit",   # transfere picos de memória da GPU para CPU
        learning_rate=2e-4,
        lr_scheduler_type="cosine",  # LR decai suavemente em curva cosseno
        warmup_ratio=0.03,           # primeiros 3% das steps aumentam o LR gradativamente
        weight_decay=0.001,
        fp16=True,
        bf16=False,
        max_grad_norm=0.3,
        logging_steps=25,
        save_strategy="epoch",
        report_to="none",
        seed=42,
    )


def load_jsonl(path: str) -> Dataset:
    records = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return Dataset.from_list(records)


def format_example(example: dict) -> dict:
    return {"text": PROMPT_TEMPLATE.format(
        instruction=example["instruction"],
        response=example["response"],
    )}


def run_training(args):
    print(f"Modelo base  : {args.model_id}")
    print(f"Dataset      : {args.train_file}\n")

    bnb_config = build_bnb_config()

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    # use_cache é incompatível com gradient checkpointing
    model.config.use_cache = False
    model.config.pretraining_tp = 1

    lora_config = build_lora_config()
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    dataset = load_jsonl(args.train_file).map(format_example)

    training_args = build_training_args(args.output_dir, args.epochs, args.batch_size)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        args=training_args,
        packing=False,
    )

    trainer.train()

    # Salva apenas os pesos do adaptador LoRA, não o modelo base completo
    trainer.model.save_pretrained(args.adapter_dir)
    tokenizer.save_pretrained(args.adapter_dir)
    print(f"\nAdaptador salvo em '{args.adapter_dir}'")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--train-file", type=str, default="data/train.jsonl")
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--adapter-dir", type=str, default=ADAPTER_DIR)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-seq-length", type=int, default=512)
    args = parser.parse_args()

    if not Path(args.train_file).exists():
        raise FileNotFoundError(
            f"Arquivo de treino não encontrado: '{args.train_file}'\n"
            "Execute primeiro: python generate_dataset.py"
        )

    run_training(args)


if __name__ == "__main__":
    main()
