#!/usr/bin/env bash
# Fails when a non-release diff edits CHANGELOG.md below the first released heading (`## [X.Y.Z]`).
# Merging main after a release can silently file an open PR's bullet under the released version.
# Usage: tools/check-changelog.sh [base-ref]
set -euo pipefail
base=${1:-origin/main}

if ! git rev-parse --verify -q "$base" >/dev/null 2>&1; then
  exit 0
fi

# A release branch bumps Cargo.toml version and moves entries out of Unreleased on purpose.
base_ver=$(git show "$base:Cargo.toml" 2>/dev/null | sed -nE 's/^version = "([^"]+)"/\1/p' | head -n1 || true)
head_ver=$(sed -nE 's/^version = "([^"]+)"/\1/p' Cargo.toml | head -n1 || true)
if [ -n "$base_ver" ] && [ -n "$head_ver" ] && [ "$base_ver" != "$head_ver" ]; then
  exit 0
fi

[ -f CHANGELOG.md ] || exit 0
if git diff --quiet "$base" -- CHANGELOG.md; then
  exit 0
fi

first_rel=$(grep -nE '^## \[[0-9]+\.[0-9]+\.[0-9]+' CHANGELOG.md | head -n1 | cut -d: -f1 || true)
[ -n "$first_rel" ] || exit 0

bad=$(git diff -U0 "$base" -- CHANGELOG.md | awk -v rel="$first_rel" '
  /^@@ / {
    split($3, a, ",")
    sub(/^\+/, "", a[1])
    line = a[1] + 0
    next
  }
  /^\+[^+]/ {
    if (line >= rel) {
      printf "line %d: %s\n", line, substr($0, 2)
    }
    line++
  }
')

if [ -n "$bad" ]; then
  echo "check-changelog: CHANGELOG.md edits released section (first release at line $first_rel):" >&2
  printf '%s\n' "$bad" >&2
  echo "Move new bullets back under ## [Unreleased]." >&2
  exit 1
fi
