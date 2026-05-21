FROM python:3.12-slim

# System deps:
#   build-essential  → compiles annoy C++ extension
#   libgomp1         → OpenMP required by implicit (ALS/BPR)
#   git              → some pip packages fetch via git
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libgomp1 \
        git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only PyTorch first.
# If we let sentence-transformers pull it, pip defaults to the CUDA wheel (~2 GB).
RUN pip install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cpu

# Install app dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code only — models/ and data/ are mounted at runtime
COPY src/   ./src/
COPY app/   ./app/

EXPOSE 8501

# Streamlit config via env vars
ENV STREAMLIT_SERVER_PORT=8501
ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0
ENV STREAMLIT_SERVER_HEADLESS=true
ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

CMD ["streamlit", "run", "app/main.py"]
