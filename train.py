from unsloth import FastLanguageModel
from trl import SFTTrainer, DPOTrainer
from datasets import load_dataset
import torch

# Load 4-bit base model
model, tokenizer = FastLanguageModel.from_pretrained(
    "nvidia/Nemotron-Nano-8B",
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
)

model = FastLanguageModel.get_peft_model(
    model, r=16, target_modules=["q_proj", "v_proj"], lora_alpha=16
)

# SFT: Instruction Tuning
dataset = load_dataset("json", data_files="data.jsonl", split="train")
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    dataset_text_field="output",
    max_seq_length=2048,
    args=TrainingArguments(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_steps=10,
        max_steps=200,  # 10k samples
        output_dir="lora-disaster",
        fp16=not torch.cuda.bf16_supported(),
    ),
)
trainer.train()
model.save_pretrained("lora-disaster")

# DPO: Alignment (5k ranked pairs)
dpo_dataset = load_dataset("json", data_files="ranked_pairs.jsonl")
dpo_trainer = DPOTrainer(
    model, ref_model=None, train_dataset=dpo_dataset, beta=0.1, max_length=512
)
dpo_trainer.train()

print("✅ QLoRA + DPO complete: lora-disaster")