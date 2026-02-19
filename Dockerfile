# Use lightweight Python base image
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Copy entire project
COPY . /app

# Install system dependencies
RUN apt-get update && apt-get install -y build-essential

# Install CPU-only PyTorch first (IMPORTANT)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Install remaining dependencies
RUN pip install --no-cache-dir \
    fastapi \
    uvicorn \
    pandas \
    scikit-learn \
    joblib \
    faiss-cpu \
    ollama \
    requests \
    sentence-transformers

# Expose API port
EXPOSE 8000

# Start FastAPI
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
