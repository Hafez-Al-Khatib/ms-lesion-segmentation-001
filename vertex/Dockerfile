# Vertex AI custom training container (GPU).
# Build:  gcloud builds submit --tag gcr.io/PROJECT_ID/ms-lesion-trainer -f vertex/Dockerfile .
FROM us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-4.py310:latest

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir monai>=1.4.0 nibabel>=5.0 pyyaml matplotlib scikit-image tqdm

COPY src/ ./src/
COPY configs/ ./configs/

# Vertex AI runs the container with the args from the job spec.
ENTRYPOINT ["python", "-m", "src.train"]
