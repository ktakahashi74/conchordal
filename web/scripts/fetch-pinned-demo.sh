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
archive="conchordal-demo-$tag.tar.gz"
gh release download "$tag" -p "$archive" -D "$RUNNER_TEMP"
tar xzf "$RUNNER_TEMP/$archive" -C web/static demo-assets
jq -e --arg tag "$tag" '.tag == $tag' web/static/demo-assets/build.json >/dev/null
echo "available=true" >> "$GITHUB_OUTPUT"
