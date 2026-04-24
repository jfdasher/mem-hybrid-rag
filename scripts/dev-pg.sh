#!/usr/bin/env bash
# Spin up a local Postgres with pgvector for manual testing.
set -euo pipefail

CONTAINER_NAME="hybridrag-dev-pg"

if docker ps --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
    echo "Container ${CONTAINER_NAME} is already running."
else
    docker run --rm -d \
      --name "${CONTAINER_NAME}" \
      -e POSTGRES_PASSWORD=hybridrag \
      -e POSTGRES_USER=hybridrag \
      -e POSTGRES_DB=hybridrag \
      -p 5433:5432 \
      pgvector/pgvector:pg16
    echo "Started ${CONTAINER_NAME}."
fi

echo
echo "Export this before running the CLI:"
echo "  export HYBRIDRAG_DATABASE_URL=postgresql://hybridrag:hybridrag@localhost:5433/hybridrag"
