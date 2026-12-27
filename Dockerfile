FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 CLAIMCHECK_HOME=/data

COPY requirements.txt .
# CPU build of torch first, so the requirements do not pull in the CUDA one
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install --no-cache-dir -r requirements.txt

COPY claimcheck ./claimcheck
COPY tests ./tests
COPY Makefile pyproject.toml ./

# Build a fixture corpus at image build time so `docker run` is immediately useful.
RUN python -m claimcheck --home /data fixtures --n 200 \
 && python -m claimcheck --home /data build \
 && python -m claimcheck --home /data claims --n 60 \
 && python -m claimcheck --home /data train

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/healthz')"
CMD ["python", "-m", "claimcheck", "--home", "/data", "serve", "--host", "0.0.0.0"]
