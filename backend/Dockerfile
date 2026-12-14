# Image for AWS Lambda (build context: backend/): the FastAPI app in api.py behind the AWS Lambda Web Adapter,
# which turns Lambda invocations into normal HTTP requests to uvicorn.
FROM python:3.11-slim

# Lambda: the filesystem is read-only except /tmp, and the process does not run as root.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    PORT=8000 \
    AWS_LWA_PORT=8000 \
    AWS_LWA_READINESS_CHECK_PATH=/health \
    AWS_LWA_ASYNC_INIT=true

COPY --from=public.ecr.aws/awsguru/aws-lambda-adapter:0.9.1 /lambda-adapter /opt/extensions/lambda-adapter

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api.py rag_pipeline.py ./

CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${PORT}"]
