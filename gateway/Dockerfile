FROM python:3.12-slim

WORKDIR /app

# 仅装网关运行所需，保持镜像精简
COPY gateway/requirements.txt /app/gateway/requirements.txt
RUN pip install --no-cache-dir -r /app/gateway/requirements.txt

COPY gateway /app/gateway

ENV PYTHONUNBUFFERED=1
EXPOSE 8000

# 生产可调 --workers；async I/O 已能并发编排检测/VLM 调用
CMD ["uvicorn", "gateway.main:app", "--host", "0.0.0.0", "--port", "8000"]
