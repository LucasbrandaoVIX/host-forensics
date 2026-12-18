#!/usr/bin/env bash
# Publish the built HoSTBench standalone HTML snapshot to the `gh-pages` branch.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${1:-${ROOT}/eval_results/global_v1/history/hostbench.html}"
MSG="${2:-chore(pages): update HoSTBench snapshot}"

if [[ ! -f "${SRC}" ]]; then
    echo "Snapshot not found: ${SRC}" >&2
    exit 1
fi

TMP_WT="$(mktemp -d)"
cleanup() {
    git -C "${ROOT}" worktree remove --force "${TMP_WT}" 2>/dev/null || rm -rf "${TMP_WT}"
}
trap cleanup EXIT

git -C "${ROOT}" fetch origin gh-pages 2>/dev/null || true

if git -C "${ROOT}" show-ref --verify --quiet refs/remotes/origin/gh-pages; then
    git -C "${ROOT}" worktree add --detach "${TMP_WT}" origin/gh-pages
    git -C "${TMP_WT}" checkout -B gh-pages
elif git -C "${ROOT}" show-ref --verify --quiet refs/heads/gh-pages; then
    git -C "${ROOT}" worktree add "${TMP_WT}" gh-pages
else
    git -C "${ROOT}" worktree add --detach "${TMP_WT}"
    git -C "${TMP_WT}" checkout --orphan gh-pages
    git -C "${TMP_WT}" rm -rf . >/dev/null 2>&1 || true
fi

cp -f "${SRC}" "${TMP_WT}/index.html"
: > "${TMP_WT}/.nojekyll"

git -C "${TMP_WT}" add index.html .nojekyll
if git -C "${TMP_WT}" diff --cached --quiet; then
    echo "No changes to publish on gh-pages."
else
    git -C "${TMP_WT}" commit -m "${MSG}"
fi

git -C "${TMP_WT}" push -u origin gh-pages
echo "Published ${SRC} -> origin/gh-pages"
