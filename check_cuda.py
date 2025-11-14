import torch
from importlib.metadata import version



def get_gpu_info():
    info = {
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": 0,
        "current_device": None,
        "device_name": None,
        "device_mem_gb": None,
        "llama_gpu_offload": False
    }

    print("---- PyTorch GPU Info ----")
    print("PyTorch version:", info["torch_version"])
    print("CUDA available:", info["cuda_available"])

    if info["cuda_available"]:
        info["cuda_device_count"] = torch.cuda.device_count()
        info["current_device"] = torch.cuda.current_device()
        info["device_name"] = torch.cuda.get_device_name(info["current_device"])
        info["device_mem_gb"] = torch.cuda.get_device_properties(info["current_device"]).total_memory // 1024**3
        print(f"CUDA device count: {info['cuda_device_count']}")
        print(f"Current device index: {info['current_device']}")
        print(f"Device name: {info['device_name']}")
        print(f"Device VRAM: {info['device_mem_gb']} GB")
    else:
        print("No CUDA GPU detected.")

    print("\n---- LLaMA.cpp GPU Info ----")
    try:
        import llama_cpp
        info["llama_gpu_offload"] = llama_cpp.llama_supports_gpu_offload()
        print("llama.cpp GPU offload support:", info["llama_gpu_offload"])
    except ImportError:
        print("llama_cpp not installed, skipping llama.cpp GPU check.")
    except Exception as e:
        print(f"Error checking llama.cpp GPU support: {e}")

    return info

if __name__ == "__main__":
    gpu_info = get_gpu_info()
    print("\n---- Summary ----")
    for k, v in gpu_info.items():
        print(f"{k}: {v}")
        
print('docling version:',version("docling"))    
