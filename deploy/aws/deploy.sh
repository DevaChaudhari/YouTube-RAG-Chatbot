#!/usr/bin/env bash
# Deploy to AWS: build the Lambda image, push it to ECR, create/update the stack,
# then upload the static page in web/ to Amplify.
#
# Usage: GOOGLE_API_KEY=... ./deploy/aws/deploy.sh
# Optional: AWS_REGION (default ap-southeast-2), STACK_NAME, MEMORY_SIZE (MB, default 1024),
#           SKIP_BACKEND=1 (upload only the web page), PYTHON (default python)
set -euo pipefail

REGION="${AWS_REGION:-ap-southeast-2}"
STACK="${STACK_NAME:-youtube-rag-chatbot}"
PY="${PYTHON:-python}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"

# The Windows AWS CLI ends its output with \r, which breaks URLs and IDs.
aws_text() { aws "$@" --output text | tr -d '\r'; }
stack_output() {
  aws_text cloudformation describe-stacks --region "$REGION" --stack-name "$STACK" \
    --query "Stacks[0].Outputs[?OutputKey==\`$1\`].OutputValue"
}

if [ -z "${SKIP_BACKEND:-}" ]; then
  : "${GOOGLE_API_KEY:?Set GOOGLE_API_KEY}"
  ACCOUNT_ID="$(aws_text sts get-caller-identity --query Account)"
  REGISTRY="${ACCOUNT_ID}.dkr.ecr.${REGION}.amazonaws.com"
  # A unique tag per build so Lambda always picks up the new image
  TAG="$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo build)-$(date +%Y%m%d%H%M%S)"
  IMAGE_URI="${REGISTRY}/${STACK}:${TAG}"

  echo "==> Ensuring ECR repository ${STACK}"
  if ! aws ecr describe-repositories --region "$REGION" --repository-names "$STACK" >/dev/null 2>&1; then
    aws ecr create-repository --region "$REGION" --repository-name "$STACK" >/dev/null
  fi
  # Keep only the 2 newest images so storage stays small (about $0.10 per GB-month)
  aws ecr put-lifecycle-policy --region "$REGION" --repository-name "$STACK" --lifecycle-policy-text \
    '{"rules":[{"rulePriority":1,"description":"keep 2 newest","selection":{"tagStatus":"any","countType":"imageCountMoreThan","countNumber":2},"action":{"type":"expire"}}]}' \
    >/dev/null

  echo "==> Building and pushing ${IMAGE_URI}"
  aws ecr get-login-password --region "$REGION" \
    | docker login --username AWS --password-stdin "$REGISTRY"
  # Lambda rejects multi-platform manifests, so build one plain amd64 image without provenance
  docker build --platform linux/amd64 --provenance=false -t "$IMAGE_URI" "$ROOT/backend"
  docker push "$IMAGE_URI"

  echo "==> Deploying stack ${STACK}"
  aws cloudformation deploy \
    --region "$REGION" \
    --stack-name "$STACK" \
    --template-file "$ROOT/deploy/aws/template.yaml" \
    --capabilities CAPABILITY_IAM \
    --no-fail-on-empty-changeset \
    --parameter-overrides \
      ImageUri="$IMAGE_URI" \
      GoogleApiKey="$GOOGLE_API_KEY" \
      MemorySize="${MEMORY_SIZE:-1024}"
fi

API_URL="$(stack_output ApiUrl)"; API_URL="${API_URL%/}"
SITE_URL="$(stack_output SiteUrl)"
APP_ID="$(stack_output SiteAppId)"

echo "==> Uploading web/ to Amplify app ${APP_ID}"
BUILD_DIR="$(mktemp -d)"
trap 'rm -rf "$BUILD_DIR"' EXIT
cp -r "$ROOT/web" "$BUILD_DIR/site"
echo "window.API_URL = \"${API_URL}\";" > "$BUILD_DIR/site/config.js"
"$PY" -c "import shutil, sys; shutil.make_archive(sys.argv[1], 'zip', sys.argv[2])" "$BUILD_DIR/site" "$BUILD_DIR/site"

DEPLOYMENT="$(aws_text amplify create-deployment --region "$REGION" --app-id "$APP_ID" --branch-name main \
  --query '[jobId,zipUploadUrl]')"
JOB_ID="$(echo "$DEPLOYMENT" | cut -f1)"
UPLOAD_URL="$(echo "$DEPLOYMENT" | cut -f2)"
curl -sf -X PUT -H "Content-Type: application/zip" --data-binary @"$BUILD_DIR/site.zip" "$UPLOAD_URL"
aws amplify start-deployment --region "$REGION" --app-id "$APP_ID" --branch-name main --job-id "$JOB_ID" >/dev/null

STATUS=PENDING
for _ in $(seq 1 60); do
  STATUS="$(aws_text amplify get-job --region "$REGION" --app-id "$APP_ID" --branch-name main \
    --job-id "$JOB_ID" --query job.summary.status)"
  case "$STATUS" in SUCCEED|FAILED|CANCELLED) break ;; esac
  sleep 5
done
[ "$STATUS" = SUCCEED ] || { echo "Amplify deployment ended as: $STATUS" >&2; exit 1; }

echo
echo "Site: ${SITE_URL}"
echo "API:  ${API_URL}"
