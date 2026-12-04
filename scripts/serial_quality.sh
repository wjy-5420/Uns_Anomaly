#!/usr/bin/env bash
# Run project model jobs in a single process queue and retain resource evidence.
set -euo pipefail
out="$1"
name="$2"
shift 2
mkdir -p "$out/runtime/$name"
logs="$out/runtime/$name"
exec 9>"$out/.model-queue.lock"
flock -x 9
attempt="$(date -u +%Y%m%dT%H%M%S%N)"
prefix="$logs/$attempt"
printf '%s\n' "$@" > "$prefix.argv"
while ! awk '/^MemAvailable:/ {mem=$2} /^SwapFree:/ {swap=$2} END {exit !(mem>=4194304 && mem+swap>=8388608)}' /proc/meminfo; do
    date -Is >> "$prefix.memory-wait"
    sleep 15
done
date -Is > "$prefix.started"
awk '/^(MemTotal|MemAvailable|SwapTotal|SwapFree):/' /proc/meminfo > "$prefix.memory-before"
(
    exec 9>&-
    while true; do
        printf '%s ' "$(date -Is)"
        awk '/^(MemAvailable|SwapFree):/{printf "%s%s ",$1,$2} END{print ""}' /proc/meminfo
        sleep 10
    done
) >> "$prefix.memory-samples" &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
status=0
/usr/bin/time -v -o "$prefix.time" "$@" > "$prefix.stdout" 2> "$prefix.stderr" || status=$?
awk '/^(MemTotal|MemAvailable|SwapTotal|SwapFree):/' /proc/meminfo > "$prefix.memory-after"
printf '%s\n' "$status" > "$prefix.exit"
exit "$status"
