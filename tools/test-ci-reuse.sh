#!/usr/bin/env bash
# Exercise merge reuse against a local Git history and a stub Actions API.
set -euo pipefail
script=$(cd "$(dirname "$0")" && pwd)/ci-reuse.sh
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null
export GIT_AUTHOR_NAME=test GIT_AUTHOR_EMAIL=test@example.org
export GIT_COMMITTER_NAME=$GIT_AUTHOR_NAME GIT_COMMITTER_EMAIL=$GIT_AUTHOR_EMAIL
export GITHUB_REPOSITORY=owner/project PATH="$tmp:$PATH"
cd "$tmp"
cat > gh <<'STUB'
#!/usr/bin/env bash
case "$2" in
  "repos/owner/project/actions/workflows/ci.yml/runs?event=pull_request&status=success&head_sha=$PR&per_page=10")
    echo "${RUN-123}" ;;
  repos/owner/project/actions/runs/123/artifacts)
    echo "linux-tested-$TREE"
    exit "${API_STATUS:-0}" ;;
  *) exit 1 ;;
esac
STUB
chmod +x gh
expect() {
  local got
  got=$("$script")
  if [[ $got != "reuse=$1" ]]; then
    echo "line ${BASH_LINENO[0]} expected reuse=$1, got $got" >&2
    exit 1
  fi
}
git init -q -b main
git commit -qm base --allow-empty
expect false
git switch -qc topic
echo change > file
git add file
git commit -qm topic
PR=$(git rev-parse HEAD)
TREE=$(git rev-parse 'HEAD^{tree}')
export PR TREE
git switch -q main
git merge -q --no-ff -m merge topic
expect true
RUN='' expect false
API_STATUS=1 expect false
TREE=other expect false
PR=other expect false
echo resolution > file
git commit -qam merge --amend
expect false
echo release > Cargo.toml
git add Cargo.toml
git commit -qm merge --amend
TREE=$(git rev-parse 'HEAD^{tree}')
expect false
