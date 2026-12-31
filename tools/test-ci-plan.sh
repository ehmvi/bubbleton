#!/usr/bin/env bash
# Checks tools/ci-plan.sh on a small temporary repository, without GitHub.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null
export GIT_AUTHOR_NAME=test GIT_AUTHOR_EMAIL=test@example.org
export GIT_COMMITTER_NAME=$GIT_AUTHOR_NAME GIT_COMMITTER_EMAIL=$GIT_AUTHOR_EMAIL
mkdir -p "$tmp/tools" "$tmp/src" "$tmp/docs" "$tmp/packaging" "$tmp/.github/workflows"
cp tools/ci-plan.sh "$tmp/tools/"
cd "$tmp"
git init -q
commit() { # file...: change these files, and name the commit
  for file in "$@"; do echo "$RANDOM$RANDOM" >> "$file"; done
  git add -A
  git commit -qm test
  git rev-parse HEAD
}
expect() { # passed commits, Linux package, Mac package, Mac job
  local got want checks='"ubuntu-24.04"'
  if [[ $4 == true ]]; then checks+=',"macos-15"'; fi
  got=$(PASSED=$1 tools/ci-plan.sh 2>/dev/null | tr '\n' ' ')
  want="linux_package=$2 mac_package=$3 checks=[$checks] "
  if [[ $got != "$want" ]]; then
    printf 'line %s\n  got  %s\n  want %s\n' "${BASH_LINENO[0]}" "$got" "$want" >&2
    exit 1
  fi
}
mkdir -p src/audio src/plugin/isolated tests
printf '%s\n' '#[cfg(target_os = "linux")]' 'mod jack;' > src/audio/mod.rs
printf '%s\n' '#[cfg(target_os = "linux")]' 'pub mod isolated;' \
  '#[cfg_attr(target_os = "macos", path = "editor_macos.rs")]' 'pub mod editor;' > src/plugin/mod.rs
printf '%s\n' '//! The fixture' '#![cfg(target_os = "linux")]' > tests/isolation.rs
start=$(commit src/audio/jack.rs src/plugin/isolated/rt.rs src/plugin/editor.rs tests/isolation.rs)
commit src/audio/jack.rs src/plugin/isolated/rt.rs src/plugin/editor.rs tests/isolation.rs >/dev/null
expect "$start" true false false
commit src/plugin/editor_macos.rs >/dev/null
expect "$start" true false true
echo 'mod jack;' > src/audio/mod.rs
echo 'pub mod editor;' > src/plugin/mod.rs
echo 'mod common;' > tests/isolation.rs
shared=$(commit src/main.rs)
expect "$start" true false true
commit src/audio/jack.rs >/dev/null
expect "$shared" true false true
commit tests/isolation.rs >/dev/null
expect "$(git rev-parse HEAD~1)" true false true
commit src/plugin/editor.rs >/dev/null
expect "$(git rev-parse HEAD~1)" true false true

base=$(commit src/main.rs Cargo.toml README.md .github/workflows/ci.yml)
expect "" true true true               # nothing is known to have passed
expect "0123456789abcdef" true true true # nor can that commit be found
expect "$base" false false false       # a merge that changes nothing
docs=$(commit README.md docs/releasing.md .github/workflows/release.yml)
expect "$base" false false false
code=$(commit src/main.rs)
expect "$docs $base" true false true
commit README.md >/dev/null
expect "$docs $base" true false true   # the code before it never passed
expect "$code $docs" false false false
commit packaging/Info.plist >/dev/null
expect "$code" true true true
commit tools/new.sh >/dev/null         # an unknown file counts for the Mac tests
expect "$(git rev-parse HEAD~1)" false false true
commit .github/workflows/ci.yml >/dev/null
expect "$(git rev-parse HEAD~1)" true true true

# Two independent PRs changed different jobs. Each half of the merge already passed.
workflow() {
  cat > .github/workflows/ci.yml <<EOF
name: CI
env: {MODE: $1}
jobs:
  plan: {name: plan}
  check: {name: check-$2, needs: ${5:-plan}}
  nix: {name: nix-$3, needs: plan}
  plugins: {name: plugins-$4, needs: plan}
EOF
  git add .github/workflows/ci.yml
  git commit -qm workflow
  git rev-parse HEAD
}
left=$(workflow normal 1 1 1)
right=$(workflow normal 2 2 2)
both=$(workflow normal 1 2 2)
if command -v yq >/dev/null; then
  expect "$left" true false false
  expect "$right" false true true
  expect "$left $right" false false false
  workflow normal 1 2 3 >/dev/null
  expect "$both" true false false
  workflow normal 1 2 2 nix >/dev/null
  expect "$both" true true true
  workflow changed 1 2 2 >/dev/null
  expect "$both" true true true
fi
# A broken parser never grants reuse across workflow changes.
yq() { return 1; }
export -f yq
expect "$left $right" true true true
commit tools/fetch-test-plugins.sh >/dev/null
expect "$(git rev-parse HEAD~1)" true false false
