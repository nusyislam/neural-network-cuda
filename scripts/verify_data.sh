#!/usr/bin/env bash
# Compare sha256 checksums of data/processed/ with another checkout's (default ~/dtree),
# file by file. Exits 1 if any file differs or is missing on either side.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OTHER="${1:-$HOME/dtree}/data/processed"
MINE="$ROOT/data/processed"
status=0
n=0
for f in $( (ls "$MINE"; ls "$OTHER") | sort -u); do
  n=$((n + 1))
  if [ ! -f "$MINE/$f" ] || [ ! -f "$OTHER/$f" ]; then
    printf '%-28s MISSING (%s)\n' "$f" "$([ -f "$MINE/$f" ] && echo "not in $OTHER" || echo "not in $MINE")"; status=1; continue
  fi
  a=$(sha256sum "$MINE/$f" | cut -c1-64); b=$(sha256sum "$OTHER/$f" | cut -c1-64)
  if [ "$a" = "$b" ]; then printf '%-28s %s  MATCH\n' "$f" "${a:0:16}"
  else printf '%-28s %s vs %s  DIFFER\n' "$f" "${a:0:16}" "${b:0:16}"; status=1; fi
done
echo "$n files compared: $([ $status = 0 ] && echo 'all identical' || echo 'DIFFERENCES FOUND')"
exit $status
