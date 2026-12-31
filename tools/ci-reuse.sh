#!/usr/bin/env bash
# A successful PR run names its head commit, but tests GitHub's temporary merge.
# Require both that PR head and the tree recorded by its Linux job. Missing proof
# (including expired artifacts and API errors) leaves the job enabled.
set -euo pipefail

can_reuse() {
  local repo=$GITHUB_REPOSITORY pr tree run
  pr=$(git rev-parse --verify HEAD^2 2>/dev/null) || return 1
  # Keep a fresh main-branch dependency cache when the toolchain or manifest changes.
  git diff --quiet HEAD^1 HEAD -- Cargo.toml Cargo.lock rust-toolchain.toml .cargo || return 1
  tree=$(git rev-parse 'HEAD^{tree}') || return 1
  run=$(gh api "repos/$repo/actions/workflows/ci.yml/runs?event=pull_request&status=success&head_sha=$pr&per_page=10" \
    --jq ".workflow_runs[] | select(.head_repository.full_name == \"$repo\" and .head_sha == \"$pr\") | .id" | head -n1) || return 1
  [[ $run =~ ^[0-9]+$ ]] || return 1
  gh api "repos/$repo/actions/runs/$run/artifacts" \
    --jq ".artifacts[] | select(.expired == false) | .name" | grep -Fx "linux-tested-$tree" >/dev/null
}

if can_reuse; then
  echo 'reuse=true'
else
  echo 'reuse=false'
fi
