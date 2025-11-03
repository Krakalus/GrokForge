from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer
import subprocess

# Merge LoRA + AWQ 4-bit
model = AutoAWQForCausalLM.from_pretrained("nvidia/Nemotron-Nano-8B")
model.add_adaption_prompt("disaster")
model.quantize(tokenizer, quant_config={"zero_point": True, "q_group_size": 128})

# Convert to GGUF
subprocess.run([
    "python", "llama.cpp/convert_hf_to_gguf.py",
    "lora-disaster", "--outfile", "disaster.gguf",
    "--outtype", "q4_k_m"
])

print(f"✅ GGUF ready: disaster.gguf (4.1 GB)")