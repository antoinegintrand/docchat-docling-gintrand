# Use NVIDIA CUDA 12.4 developer image (includes nvcc)
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake git curl wget \
    libgl1 libsm6 libxext6 libxrender-dev \
    python3 python3-pip python3-dev \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip and install build tools
RUN python3 -m pip install --upgrade pip setuptools wheel scikit-build ninja

# Install PyTorch with CUDA backend
RUN pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Copy your requirements (excluding llama-cpp-python)
COPY requirements.txt /app/requirements.txt
RUN sed -i '/llama-cpp-python/d' requirements.txt
RUN pip install -r requirements.txt

# ---------------------------------------------------
# 🧩 Fix for missing CUDA driver libs during build
# (links CUDA stubs so build works inside Docker)
# ---------------------------------------------------
RUN ln -s /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/libcuda.so && \
    ln -s /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/libcuda.so.1

# ---------------------------------------------------
# ✅ Build llama-cpp-python with full CUDA support
# ---------------------------------------------------
RUN git clone --recurse-submodules https://github.com/abetlen/llama-cpp-python.git /tmp/llama-cpp-python \
    && CMAKE_ARGS="-DGGML_CUDA=on -DGGML_CUDA_F16=on -DCMAKE_CUDA_ARCHITECTURES=89" FORCE_CMAKE=1 \
       pip install --no-cache-dir /tmp/llama-cpp-python \
    && rm -rf /tmp/llama-cpp-python

# Copy your source code
COPY . /app

# Expose port
EXPOSE 7860

# Launch app
CMD ["python3", "app.py"]
