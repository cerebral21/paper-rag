#!/usr/bin/env bash
# Run a command; if it fails, put the end of its output in an error annotation,
# which is readable without signing in (job logs are not).
#   .github/annotate.sh "<title>" <command> [args...]
set -o pipefail
title="$1"
shift
log="$(mktemp)"
"$@" 2>&1 | tee "$log"
status=$?
if [ "$status" -ne 0 ]; then
    tail_text="$(tail -n 60 "$log" | tail -c 30000)"
    tail_text="${tail_text//'%'/'%25'}"
    tail_text="${tail_text//$'\r'/}"
    tail_text="${tail_text//$'\n'/'%0A'}"
    echo "::error title=${title}::${tail_text}"
fi
exit "$status"
