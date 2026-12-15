#!/usr/bin/env bash
# Decides whether the nightly job, every 4 hours, starts a nightly build of a branch. It does not
# when the nightly's notes already name the branch head (publish-nightly.sh writes them last), or
# when a publishing nightly run of that head is queued, running or finished, a failed one included:
# a failing head is not rebuilt on every check, only once the branch moves or a run is forced. A
# cancelled run does not count, nor does a test run that does not publish.
#
# usage: nightly-check.sh <branch> [force]
# Prints sha=<head> and dispatch=true|false, for $GITHUB_OUTPUT, and the reason on stderr.
set -euo pipefail

branch=$1 force=${2:-false}
repo=${GITHUB_REPOSITORY:?}

decision() {
    echo "dispatch=$1"
    echo "$2" | tee -a "${GITHUB_STEP_SUMMARY:-/dev/null}" >&2
    exit 0
}

head=$(gh api "repos/$repo/commits/$branch" --jq .sha)
echo "sha=$head"
if [ "$force" = true ]; then
    decision true "Manual build requested for $branch at $head."
fi

notes=$(gh release view nightly --repo "$repo" --json body --jq .body 2> /dev/null || true)
if grep -qF -- "$head" <<< "$notes"; then
    decision false "Skipped: the nightly is already $branch at $head."
fi

export NIGHTLY_TITLE="release-binaries nightly $head"
run=$(gh run list --repo "$repo" --workflow release-binaries.yml --branch "$branch" \
    --event workflow_dispatch --limit 100 --json displayTitle,status,conclusion,url \
    --jq '[.[] | select(.displayTitle == env.NIGHTLY_TITLE)
                | select(.status != "completed" or .conclusion != "cancelled")][0] // empty
          | "\(if .status == "completed" then .conclusion else .status end): \(.url)"')
if [ -n "$run" ]; then
    decision false "Skipped: existing nightly for $head, $run"
fi

decision true "$branch moved to $head since the last nightly."
