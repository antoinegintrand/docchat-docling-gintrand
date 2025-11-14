# agents/local_llama.py
from llama_cpp import Llama
import threading
import torch

# Global shared model instance and lock (for thread safety)
_MODEL_INSTANCE = None
_LOCK = threading.Lock()

# Path to your local model inside Docker
MODEL_PATH = "/app/models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
MODEL_PATH = "/app/models/granite-3.1-8b-instruct-q4_k_m.gguf"

# Context size and GPU layer configuration
N_CTX = 8192
#N_CTX = 16384
GPU_LAYERS = 16  # adjust according to your GPU VRAM

def get_local_llama():
    """
    Lazily load and return a shared LLaMA model instance.
    All agents should use this to reuse the same model, saving memory and load time.
    Thread-safe.
    """
    global _MODEL_INSTANCE
    with _LOCK:
        if _MODEL_INSTANCE is None:
            use_gpu = torch.cuda.is_available()
            gpu_layers = GPU_LAYERS if use_gpu else 0

            print(f"Loading local LLaMA model from: {MODEL_PATH}")
            print(f"CUDA detected: {use_gpu} → using GPU layers: {gpu_layers}")

            _MODEL_INSTANCE = Llama(
                model_path=MODEL_PATH,
                n_ctx=N_CTX,
                n_gpu_layers=gpu_layers
            )
            print("Local LLaMA model loaded successfully.")

        return _MODEL_INSTANCE
