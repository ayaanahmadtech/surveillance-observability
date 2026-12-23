FROM python:3.13-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

RUN python -m pip install --no-cache-dir \
    torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu

RUN python -m pip install --no-cache-dir \
    opencv-python-headless \
    numpy \
    pillow \
    requests \
    prometheus-client

COPY app/ ./app/

EXPOSE 8000

CMD ["python", "-m", "app.exporter"]