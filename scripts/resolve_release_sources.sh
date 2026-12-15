#!/usr/bin/env bash
# Pin each releasable corpus's :latest tokens artifact, as JSON on stdout:
#
#   {"greeklit": {"artifact": "ghcr.io/...@sha256:...", "license": ..., ...}}
#
# Corpora with no license in corpora.json are left out. Fails if a :latest is
# from a run that stopped partway (only its "-partial-" tag matches), since a
# release should hold whole corpora.
#
# Needs oras and jq.
set -euo pipefail

registry=ghcr.io/perseusdlcode
sources='{}'

while read -r corpus; do
  name=$(jq -r .tag_name <<<"$corpus")
  license=$(jq -r '.license // empty' <<<"$corpus")
  if [ -z "$license" ]; then
    echo "::warning::No license recorded for ${name} in corpora.json; leaving it out of the release." >&2
    continue
  fi

  artifact="${registry}/mvp-tokens-${name}"
  digest=$(oras resolve "${artifact}:latest")

  # The tag that shares :latest's digest names the commits it was built from.
  # Newest tags are listed last, so search from the end.
  tags=$(oras repo tags "$artifact")
  built_from=
  while read -r tag; do
    if [ "$(oras resolve "${artifact}:${tag}")" = "$digest" ]; then
      built_from=$tag
      break
    fi
  done < <(awk '/^[0-9a-f]{40}-/ { line[++n] = $0 } END { while (n) print line[n--] }' <<<"$tags")

  if ! [[ "$built_from" =~ ^([0-9a-f]{40})-([0-9a-f]{12})$ ]]; then
    echo "::error::${artifact}:latest isn't a complete run (tag: ${built_from:-none}). Release again once tokenization finishes." >&2
    exit 1
  fi

  sources=$(jq \
    --arg name "$name" \
    --arg artifact "${artifact}@${digest}" \
    --arg corpus_commit "${BASH_REMATCH[1]}" \
    --arg pipeline_commit "${BASH_REMATCH[2]}" \
    --argjson corpus "$corpus" \
    '.[$name] = {
      artifact: $artifact,
      corpus_repo: "https://github.com/\($corpus.repo_owner)/\($corpus.repo_name)",
      corpus_commit: $corpus_commit,
      pipeline_commit: $pipeline_commit,
      license: $corpus.license
    }' <<<"$sources")
done < <(jq -c '.[]' corpora.json)

jq . <<<"$sources"
