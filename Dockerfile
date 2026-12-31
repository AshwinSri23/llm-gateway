FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY gateway/ gateway/
COPY tests/__init__.py tests/fake_backend.py tests/
# Relative paths in the config (records, warm) land in /data, the only place the non-root user can write.
RUN install -d -o 10001 -g 10001 /data
ENV PYTHONPATH=/app
WORKDIR /data
USER 10001:10001
CMD ["python", "-m", "gateway", "--config", "/etc/gateway/config.yaml"]
