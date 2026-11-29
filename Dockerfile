FROM python:3.11-slim

WORKDIR /app

# Install CPU-only PyTorch to stay fast and lightweight, then install API dependencies
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir fastapi uvicorn pydantic numpy

COPY . .

EXPOSE 7860

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]