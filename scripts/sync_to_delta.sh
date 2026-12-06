#!/usr/bin/env bash
# Copy this working tree to Delta (~/cs598-skip-vote) over the shared `ssh delta` connection.
# --checksum without -t: only files whose *content* changed are sent, and they get a fresh mtime on Delta,
# so `make` always rebuilds what changed. (Plain `rsync -a` keeps laptop mtimes and can leave stale binaries.)
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -x scripts/dssh ]] && ssh -O check delta-auto >/dev/null 2>&1 || { echo "sync: no open Delta connection; run ssh delta first" >&2; exit 255; }
rsync -e "ssh -F $HOME/.ssh/config" -rlz --checksum --delete --exclude '.DS_Store' --exclude 'build*/' --exclude 'results/raw/' ./ delta-auto:cs598-skip-vote/
