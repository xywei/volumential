#!/usr/bin/env bash
# Watch the runner's memory while a long command runs, and keep one runaway
# process from taking the whole runner down with it.
#
# A GitHub-hosted runner that runs out of memory loses contact with GitHub:
# the job ends with "The runner has received a shutdown signal" or "The hosted
# runner lost communication with the server", the log stops mid-run, and
# nothing after that point -- the remaining tests, the JUnit file, the
# artifacts -- is reported.  This script samples /proc/meminfo every INTERVAL
# seconds.  When the memory available falls below FLOOR_MIB, it kills the
# python process with the largest resident set, which under pytest-xdist is a
# worker: xdist reports the worker as crashed, names the test it was running,
# starts a replacement, and the rest of the suite still runs and reports.
#
# Every sample is appended to LOG: the memory in use, and the resident sets of
# the four largest python processes.  On SIGTERM or SIGINT the script prints
# the peak (to the job summary as well, when there is one) and exits 0.
#
# usage: memory_guard.sh LOG [FLOOR_MIB [INTERVAL_S]]

set -u

log=$1
floor_kib=$(( ${2:-1536} * 1024 ))
interval=${3:-1}

total_kib=$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)
peak_kib=0
peak_at=""

report() {
  local msg
  msg="memory guard: peak in use $(( peak_kib / 1024 )) MiB"
  msg+=" of $(( total_kib / 1024 )) MiB${peak_at:+ (at $peak_at UTC)}"
  echo "$msg"
  if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
    echo "$msg" >> "$GITHUB_STEP_SUMMARY"
  fi
  exit 0
}
trap report TERM INT

while :; do
  avail_kib=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
  used_kib=$(( total_kib - avail_kib ))
  now=$(date -u +%H:%M:%S)
  if (( used_kib > peak_kib )); then
    peak_kib=$used_kib
    peak_at=$now
  fi

  top=$(ps -eo pid=,rss=,comm= --sort=-rss \
    | awk '$3 ~ /^python/ {printf "%s:%dMiB ", $1, $2 / 1024; if (++n == 4) exit}')
  echo "$now used=$(( used_kib / 1024 ))MiB python=[${top% }]" >> "$log"

  if (( avail_kib < floor_kib )); then
    read -r victim rss_kib < <(ps -eo pid=,rss=,comm= --sort=-rss \
      | awk '$3 ~ /^python/ {print $1, $2; exit}')
    if [ -n "${victim:-}" ]; then
      echo "::error::memory guard: $(( avail_kib / 1024 )) MiB available;" \
        "killing python process $victim (resident $(( rss_kib / 1024 )) MiB)"
      echo "$now killed $victim" >> "$log"
      kill -KILL "$victim" 2>/dev/null || true
    fi
  fi

  # Sleep in the background and wait for it, so that a TERM is handled at
  # once rather than after the sleep.
  sleep "$interval" &
  wait $!
done
