import gradio as gr
import redis
from llama_cpp import Llama

# Redis cache (Upstash free tier)
r = redis.Redis.from_url("redis://default:password@upstash-url")

# Load GGUF model
llm = Llama("disaster.gguf", n_ctx=2048, n_gpu_layers=35)

def chat(message, history):
    # Cache check
    cache_key = f"disaster:{hash(message)}"
    if r.exists(cache_key):
        return r.get(cache_key).decode()
    
    # Generate
    output = llm(message, max_tokens=256, temperature=0.7)["choices"][0]["text"]
    
    # Cache + cost tracking
    r.set(cache_key, output, ex=3600)
    cost = "₹0.018" if r.llen("usage") < 10000 else "Free"
    
    return output

# Gradio UI
demo = gr.ChatInterface(
    chat,
    title="GrokForge Disaster AI",
    description="Hindi/English rescue agent | Free: 10k queries"
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", share=True)