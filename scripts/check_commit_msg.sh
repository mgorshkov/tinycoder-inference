#!/usr/bin/env bash
# Check that commit messages are a single line of at most 255 characters
# (AGENTS.md, "Versioning and commits").
#
# The rules are one line, subject only -- no body, no paragraphs -- and at most 255
# characters.  Prose alone was not enough to keep them, so this makes them checkable.
#
#   ./scripts/check_commit_msg.sh              # all commits on this branch vs main
#   ./scripts/check_commit_msg.sh <rev-range>  # e.g. main..HEAD, or HEAD~3..HEAD
#   ./scripts/check_commit_msg.sh <sha>        # one commit
#
# Exits 0 when every message is one line and within the limit, 1 otherwise, and
# prints the offenders with the first extra line they carry or their length.
set -uo pipefail

range="${1:-origin/main..HEAD}"
case "$range" in
    *..*) shas="$(git rev-list "$range" 2>/dev/null)" ;;
    *)    if git rev-parse --verify --quiet "$range^{commit}" >/dev/null 2>&1; then
              shas="$(git rev-parse "$range")"
          else
              shas=""
          fi ;;
esac
if [ -z "$shas" ] && ! git rev-parse --verify --quiet "${range%%..*}" >/dev/null 2>&1 \
   && ! git rev-parse --verify --quiet "$range^{commit}" >/dev/null 2>&1; then
    echo "check_commit_msg: cannot resolve '$range' (try main..HEAD)" >&2
    exit 2
fi
if [ -z "$shas" ]; then
    echo "check_commit_msg: no commits in '$range'"
    exit 0
fi

bad=0
checked=0
# Longest allowed subject, in characters.
maxLen=255
for sha in $shas; do
    checked=$((checked + 1))
    # Body lines, i.e. everything after the subject, ignoring the trailing blank.
    body="$(git log -1 --format='%b' "$sha" | sed -e 's/[[:space:]]*$//' | grep -c '[^[:space:]]')"
    subject="$(git log -1 --format='%s' "$sha")"
    if [ "$body" -gt 0 ]; then
        bad=$((bad + 1))
        echo "FAIL ${sha:0:9}  body has ${body} non-blank line(s) after the subject"
        echo "     subject: ${subject}"
        git log -1 --format='%b' "$sha" | grep '[^[:space:]]' | head -2 | sed 's/^/     extra:   /'
    fi
    len="${#subject}"
    if [ "$len" -gt "$maxLen" ]; then
        bad=$((bad + 1))
        echo "FAIL ${sha:0:9}  subject is ${len} characters, limit ${maxLen}"
    fi
done

if [ "$bad" -eq 0 ]; then
    echo "check_commit_msg: ${checked} commit(s) in '$range' are one line and within ${maxLen} characters — OK"
    exit 0
fi
echo "check_commit_msg: ${bad} of ${checked} commit(s) carry a body or exceed ${maxLen} characters; squash, amend or shorten them" >&2
exit 1
