#!/usr/bin/env bash
# check_headers.sh — every source file must start with the project header.
#
# The header is the MIT block every file in this tree already carries, and it has
# to be BYTE-IDENTICAL: a run over this tree found five variants that differed in
# a leading space and in how one sentence was wrapped, which makes "does it have
# the header" unanswerable by inspection and turns a license audit into a diff
# review.  include/AlignedVector.hpp is the reference copy.
#
#   ./scripts/check_headers.sh          # exits non-zero, listing offenders
#   ./scripts/check_headers.sh --fix    # prepend/normalise instead of failing
#
# Exit status: 0 only when every *.cpp, *.cu, *.cuh and *.hpp file starts with the
# canonical block.
set -uo pipefail

cd "$(dirname "$0")/.." || exit 2

REF="include/AlignedVector.hpp"
if [ ! -f "$REF" ]; then
    echo "reference file $REF is missing" >&2
    exit 2
fi

# The canonical header: the first comment block of the reference file, up to and
# including its closing '*/', plus the blank line that follows it.
CANON_END=$(awk '/^\*\/$/{print NR; exit}' "$REF")
if [ -z "${CANON_END:-}" ]; then
    echo "cannot find the closing '*/' of the header in $REF" >&2
    exit 2
fi

files=$(git ls-files '*.cpp' '*.cu' '*.cuh' '*.hpp')
missing=0
bad=0
for f in $files; do
    if ! head -n 24 "$f" | grep -q "TinyCoder AI"; then
        missing=$((missing + 1))
        printf 'MISSING  %s\n' "$f"
        if [ "${1:-}" = "--fix" ]; then
            { head -n "$CANON_END" "$REF"; echo; cat "$f"; } > "$f.tmp" && mv "$f.tmp" "$f"
        fi
    elif ! diff -q <(head -n "$CANON_END" "$REF") <(head -n "$CANON_END" "$f") > /dev/null; then
        bad=$((bad + 1))
        printf 'VARIANT  %s\n' "$f"
        if [ "${1:-}" = "--fix" ]; then
            # Replace the file's leading block with the canonical one.  The block
            # is expected at the top of the file, which is where the reference put
            # it; a variant lower down is a whole-file review, not a fix.
            { head -n "$CANON_END" "$REF"; echo; tail -n +"$((CANON_END + 1))" "$f"; } \
                > "$f.tmp" && mv "$f.tmp" "$f"
        fi
    fi
done

if [ "$missing" -ne 0 ] || [ "$bad" -ne 0 ]; then
    printf '\n%d file(s) without the header, %d with a variant of it\n' "$missing" "$bad" >&2
    [ "${1:-}" = "--fix" ] && exit 0
    exit 1
fi

printf 'all %d source files carry the canonical header\n' "$(echo "$files" | wc -l)"
