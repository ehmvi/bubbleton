#!/usr/bin/env bash
# Prints which CI jobs this commit needs, as lines for GITHUB_OUTPUT. A job is needed when a file
# it reads differs from every recent commit that passed CI. A commit that passed with a job
# skipped counts too: an older one with the same files had run it.
# Every doubt (no answer from GitHub, no such commit) means the job runs.
#   PASSED="<commit> ..." replaces the question to GitHub (tools/test-ci-plan.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
repo=${GITHUB_REPOSITORY:-ehmvi/Bubbleton}
head=${1:-HEAD}

# Changes to shared settings or planning invalidate all jobs. The Mac matrix and
# the two Linux package jobs depend only on plan, never on each other's outputs.
workflow=.github/workflows/ci.yml
same_ci() {
  local sha=$1 group=$2 filter before after
  git diff --quiet "$sha" "$head" -- tools/ci-plan.sh || return 1
  git diff --quiet "$sha" "$head" -- "$workflow" && return 0
  # The Ubuntu image provides yq v4. Without it, run the jobs as before.
  command -v yq >/dev/null || return 1
  case $group in
    mac) filter='del(.jobs.nix, .jobs.plugins)' ;;
    linux) filter='del(.jobs.check)' ;;
    *) return 1 ;;
  esac
  # Stop reusing across workflow edits if the jobs ever depend on each other.
  filter="select(.jobs.plan != null and .jobs.check.needs == \"plan\" and
    .jobs.nix.needs == \"plan\" and (.jobs.plugins == null or .jobs.plugins.needs == \"plan\")) | $filter"
  before=$(git show "$sha:$workflow" | yq -e -o=json -I=0 "$filter") || return 1
  after=$(git show "$head:$workflow" | yq -e -o=json -I=0 "$filter") || return 1
  [[ -n $before && $before == "$after" ]]
}

# Anything new counts, so this names what the Mac tests do not read.
mac=(. ':!.github' ':!.githooks' ':!docs' ':!*.md' ':!.gitignore'
  ':!tools/ci-plan.sh' ':!tools/test-ci-plan.sh' ':!tools/retry-mac.sh' ':!tools/package.sh'
  ':!tools/package-macos.sh' ':!tools/private-pipewire.sh' ':!tools/run-isolated.sh'
  ':!tools/fetch-test-plugins.sh')
# The flake and the fixture job run together.
nix=(flake.nix flake.lock Cargo.toml Cargo.lock LICENSE src assets tests examples packaging
  tools/nix-shell.sh tools/fetch-test-plugins.sh)
# The Mac tests already build src on that system. What only Nix can break is the packaging.
# A release changes Cargo.toml, so every version is still built.
mac_nix=(flake.nix flake.lock Cargo.toml Cargo.lock LICENSE .cargo packaging)

# Only exclude modules whose platform guards are still present. The parent
# modules themselves always count, so changing a guard triggers a fresh Mac run.
guarded() {
  local parent=$1 guard=$2 declaration=$3
  shift 3
  if git show "$head:$parent" 2>/dev/null |
    awk -v guard="$guard" -v decl="$declaration" '
      prev == guard && $0 == decl { found = 1 }
      { prev = $0 }
      END { exit !found }
    '; then
    for path in "$@"; do mac+=(":!$path"); done
  fi
}
linux='#[cfg(target_os = "linux")]'
for module in jack pw wait; do
  guarded src/audio/mod.rs "$linux" "mod $module;" "src/audio/$module.rs"
done
guarded src/plugin/mod.rs "$linux" 'pub mod isolated;' src/plugin/isolated/{mod,child,rt,shared}.rs
for module in editor host_thread; do
  guarded src/plugin/mod.rs "#[cfg_attr(target_os = \"macos\", path = \"${module}_macos.rs\")]" \
    "pub mod $module;" "src/plugin/$module.rs"
done
for test in audio_server isolation programs_server trusted_plugins; do
  if git show "$head:tests/$test.rs" 2>/dev/null |
    awk '!seen && !/^\/\/!/ && NF { seen = 1; first = $0 } END { print first }' |
    grep -Fx '#![cfg(target_os = "linux")]' >/dev/null; then
    mac+=(":!tests/$test.rs")
  fi
done

if [[ -z ${PASSED+set} ]]; then
  PASSED=$(gh api "repos/$repo/actions/workflows/ci.yml/runs?status=success&per_page=10" \
    --jq ".workflow_runs[] | select(.head_repository.full_name == \"$repo\") | .head_sha") || PASSED=
fi
known=()
for sha in $PASSED; do
  git cat-file -e "$sha^{commit}" 2>/dev/null || git fetch -q --depth=1 origin "$sha" 2>/dev/null || continue
  known+=("$sha")
done

needed() { # group name path...
  local group=$1 name=$2 sha; shift 2
  for sha in ${known[@]+"${known[@]}"}; do
    if git diff --quiet "$sha" "$head" -- "$@" && same_ci "$sha" "$group"; then
      echo "$name: same files as ${sha:0:10}, which passed" >&2
      echo false
      return
    fi
  done
  echo "$name: needed" >&2
  echo true
}
mac_tests=$(needed mac "Mac tests" "${mac[@]}")
mac_package=$(needed mac "Nix package on Mac" "${mac_nix[@]}")
echo "linux_package=$(needed linux "Nix package on Linux" "${nix[@]}")"
echo "mac_package=$mac_package"
if [[ $mac_tests == true || $mac_package == true ]]; then
  echo 'checks=["ubuntu-24.04","macos-15"]'
else
  echo 'checks=["ubuntu-24.04"]'
fi
