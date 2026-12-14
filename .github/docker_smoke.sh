#!/usr/bin/env bash
# Start the built image with no network and check it from inside: non-root,
# /health, /retrieve, /query refused at the default zero cap, HEALTHCHECK.
# No OpenAI key is given, so nothing can be spent.
#   .github/docker_smoke.sh <image>
set -euo pipefail
image="$1"
name=paper-rag-smoke

test "$(docker image inspect -f '{{.Config.User}}' "$image")" = app
if docker image inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$image" \
        | grep -E '^(MAX_SPEND_USD|OPENAI_API_KEY)='; then
    echo "the image must not set MAX_SPEND_USD or OPENAI_API_KEY"
    exit 1
fi

docker run -d --name "$name" --network none "$image"
trap 'docker logs "$name" | tail -n 40; docker rm -f "$name" >/dev/null' EXIT

for _ in $(seq 1 60); do
    state="$(docker inspect -f '{{.State.Health.Status}}' "$name")"
    if [ "$state" = healthy ]; then break; fi
    if [ "$(docker inspect -f '{{.State.Running}}' "$name")" != true ]; then
        echo "container exited"
        exit 1
    fi
    sleep 3
done
echo "HEALTHCHECK: $state"
test "$state" = healthy

docker exec -i "$name" python - <<'PY'
import json
import os
import urllib.error
import urllib.request
from importlib.metadata import distributions

import torch

BASE = "http://127.0.0.1:8000"


def call(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


assert os.getuid() != 0, "running as root"
gpu = sorted(d.metadata["Name"] for d in distributions()
             if d.metadata["Name"].lower().startswith("nvidia"))
print("torch", torch.__version__, "| uid", os.getuid(), "| nvidia packages:", gpu)
assert torch.__version__.endswith("+cpu") and not gpu
status, health = call("/health")
print("/health", status, health)
assert status == 200 and health["status"] == "ok" and health["chunks"] == 1419
assert health["spend"]["cap_usd"] == 0.0

question = {"question": "What is LambdaMART and how does it work?"}
status, r = call("/retrieve", question)
assert status == 200 and r["passages"], (status, r)
print("/retrieve", status, len(r["passages"]), "passages, top",
      r["passages"][0]["source"], r["passages"][0]["chunk_id"])

status, r = call("/query", question)
print("/query at cap 0:", status, r)
assert status == 402
PY
