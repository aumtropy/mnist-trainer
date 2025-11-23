# NVIDIA’s official PyTorch image (CUDA/cuDNN preinstalled)
FROM nvcr.io/nvidia/pytorch:24.05-py3

# Create workdir
WORKDIR /workspace

# Copy only the files needed to install deps first (better caching)
COPY requirements.txt /workspace/requirements.txt

# Install Python requirements
RUN pip install --upgrade pip && \
    pip install -r /workspace/requirements.txt

# Copy the project
COPY . /workspace

# Default command (override in docker run)
CMD ["python", "src/train_mnist_wandb.py", "--project", "mnist-trainer", "--run_name", "docker-default"]
