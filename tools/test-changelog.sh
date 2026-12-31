#!/usr/bin/env bash
# Self-test for tools/check-changelog.sh in a throwaway repository.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
script="$root/tools/check-changelog.sh"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null
export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@t
cd "$tmp"
git init -q -b main
printf '[package]\nname = "bubbleton"\nversion = "0.6.2"\n' > Cargo.toml
cat > CHANGELOG.md <<'EOF'
# Changelog

## [Unreleased]

## [0.6.2] - 2026-12-30

### Fixed
- Older fix.
EOF
git add Cargo.toml CHANGELOG.md
git commit -q -m "chore: base"
git branch origin-main

# 1. Adding under Unreleased passes.
cat > CHANGELOG.md <<'EOF'
# Changelog

## [Unreleased]

### Added
- New feature.

## [0.6.2] - 2026-12-30

### Fixed
- Older fix.
EOF
"$script" origin-main

# 2. Misfiling under [0.6.2] fails.
cat > CHANGELOG.md <<'EOF'
# Changelog

## [Unreleased]

## [0.6.2] - 2026-12-30

### Fixed
- Older fix.
- Accidentally filed under released version.
EOF
if "$script" origin-main >/dev/null 2>&1; then
  echo "test-changelog: expected misfiled bullet under [0.6.2] to fail" >&2
  exit 1
fi

# 3. A release commit that bumps Cargo.toml is allowed to edit below [Unreleased].
printf '[package]\nname = "bubbleton"\nversion = "0.6.3"\n' > Cargo.toml
"$script" origin-main
echo "test-changelog: ok"
