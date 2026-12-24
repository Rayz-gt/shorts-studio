#!/usr/bin/env bash
# Shared helpers for the usage ledger on the `usage` branch.
#   source pipeline/ledger.sh; ledger_pull; ...; ledger_push "message"
set -euo pipefail
LEDGER_DIR=/tmp/usage-ledger
LEDGER=$LEDGER_DIR/usage/ledger.json
ledger_pull() {
  git config user.name "shorts-bot"; git config user.email "shorts-bot@users.noreply.github.com"
  rm -rf "$LEDGER_DIR"; git worktree prune
  if git fetch -q origin usage; then git worktree add -q "$LEDGER_DIR" FETCH_HEAD
  else git worktree add -q --detach "$LEDGER_DIR"; (cd "$LEDGER_DIR" && git checkout -q --orphan usage && git rm -rfq . ); fi
}
ledger_push() {
  (cd "$LEDGER_DIR" && git add usage && { git diff --cached --quiet && return 0; true; } && git commit -qm "$1" && git push -q origin HEAD:usage)
}
