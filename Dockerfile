FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY gateway/ gateway/
COPY tests/__init__.py tests/fake_backend.py tests/
USER 10001
CMD ["python", "-m", "gateway", "--config", "/etc/gateway/config.yaml"]
