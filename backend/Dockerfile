FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV CHECKPOINT_DIR=/app/checkpoints
ENV REPORT_DIR=/app/reports
ENV INFERENCE_DEVICE=cpu

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt

COPY blindspot ./blindspot
COPY checkpoints ./checkpoints
COPY reports ./reports

EXPOSE 8000

CMD ["sh","-c","uvicorn blindspot.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
