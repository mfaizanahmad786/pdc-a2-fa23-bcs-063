# Food-101 inference service (FA23-BCS-063) - CPU-only PyTorch to keep the image small
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /srv

COPY app/requirements.txt /srv/app/requirements.txt
# CPU-only wheels from the PyTorch CPU index (much smaller than the CUDA wheels)
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
        -r /srv/app/requirements.txt

COPY app/ /srv/app/
COPY model.pt metrics.json /srv/

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
