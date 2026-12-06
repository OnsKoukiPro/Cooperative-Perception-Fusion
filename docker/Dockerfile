FROM nvidia/cuda:12.0.0-devel-ubuntu22.04

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies including open3d dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3.10-dev \
    python3-pip \
    git \
    wget \
    curl \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    ffmpeg \
    libgl1-mesa-glx \
    libegl1-mesa \
    libxrandr2 \
    libxss1 \
    libxcursor1 \
    libxcomposite1 \
    libasound2 \
    libxi6 \
    libxtst6 \
    libfontconfig1 \
    libdbus-1-3 \
    && rm -rf /var/lib/apt/lists/*

# Create symbolic links for python
RUN ln -s /usr/bin/python3.10 /usr/bin/python

# Set working directory
WORKDIR /workspace

# Copy requirements file
COPY docker/requirements.txt .

# Install Python dependencies
RUN pip install --upgrade pip

# Install PyTorch (simpler version)
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install spconv
RUN pip install spconv-cu121

# Install all requirements from requirements.txt
RUN pip install -r requirements.txt

# Create directories
RUN mkdir -p /workspace/data /workspace/outputs /workspace/checkpoints

# Set entrypoint
CMD ["/bin/bash"]