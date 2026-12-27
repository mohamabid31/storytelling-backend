#!/usr/bin/env sh
set -eu
exec uvicorn main:app --host 0.0.0.0 --port "${PORT:-10000}" --timeout-keep-alive 30 --limit-concurrency 512 --backlog 512
