#!/usr/bin/env bash
# Run from the repo root in the site and PR builds.
set -euo pipefail
pin=web/src/data/demo-release.json
tag=$(jq -er 'if has("tag") and .tag == null then "" else .tag | strings | select(length > 0) end' "$pin")
if [[ -z "$tag" ]]; then
  echo "No demo release is pinned."
  exit 0
fi
if [[ ! "$tag" =~ ^v[0-9]+[.][0-9]+[.][0-9]+([+-][0-9A-Za-z.+-]+)?$ ]]; then
  echo "Invalid demo release tag" >&2
  exit 1
fi
# A page left open across a deployment still asks for its own version's files, so the previous
# release stays beside the pinned one. The pinned archive is unpacked last: its build.json names
# the version that the site serves.
previous=$(gh release list --exclude-drafts --limit 100 --json tagName,publishedAt |
  jq -r --arg tag "$tag" 'sort_by(.publishedAt) | map(.tagName) | .[:index($tag) // 0] | last // empty')
if [[ -n "$previous" ]]; then
  archive="conchordal-demo-$previous.tar.gz"
  if gh release download "$previous" -p "$archive" -D "$RUNNER_TEMP"; then
    tar xzf "$RUNNER_TEMP/$archive" -C web/static demo-assets
  else
    echo "::warning::No demo assets in $previous; pages opened before this deployment must reload."
  fi
fi
archive="conchordal-demo-$tag.tar.gz"
gh release download "$tag" -p "$archive" -D "$RUNNER_TEMP"
tar xzf "$RUNNER_TEMP/$archive" -C web/static demo-assets
jq -e --arg tag "$tag" '.tag == $tag' web/static/demo-assets/build.json >/dev/null
echo "available=true" >> "$GITHUB_OUTPUT"
