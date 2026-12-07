#!/bin/bash
# Stage the small result files of the Example-2 MSM study (docs/ex2_msm_experiment.md) for a commit; never raw chains.
#
#   bash cluster/return_ex2.sh [--dry-run] [root]          (root default: runs/ex2_msm_2026-12)
#
# Adds, one file at a time (git add --sparse -f, so it works in a sparse clone):
#   <root>/prerun/*                    pre-run checks
#   <root>/compare/*                   comparison figures and summary table
#   <root>/<arm>/{manifest,beta,summary}.json and <root>/<arm>/post/*   for every arm
# Refuses chains/, warmup.npz and state/segment files.  Missing pieces are reported, not fatal.
# Then:  git commit -m "results: ex2 MSM study" && git push -u origin <branch>
set -uo pipefail
dry=0; [[ "${1:-}" == "--dry-run" ]] && { dry=1; shift; }
root="${1:-runs/ex2_msm_2026-12}"; root="${root%/}"
cd "$(git rev-parse --show-toplevel)"
[[ -d "$root" ]] || { echo "no such folder: $root"; exit 1; }
added=0; skipped=0; missing=0
add() {
    case "$1" in */chains/*|*warmup.npz|*seg_*.npz|*state*.npz) skipped=$((skipped+1)); return;; esac
    if (( dry )); then echo "would add $1"; else git add --sparse -f -- "$1"; fi
    added=$((added+1))
}
for d in prerun compare; do   # the _p2 study has no prerun/ (reported as missing; harmless)
    if [[ -d "$root/$d" ]]; then while IFS= read -r f; do add "$f"; done < <(find "$root/$d" -type f | sort)
    else echo "MISSING $root/$d"; missing=$((missing+1)); fi
done
for arm in ga g1 m2_a m4_a m2_1 m4_1 m2_s m4_s gb16 gb4; do
    d="$root/$arm"
    [[ -d "$d" ]] || { echo "MISSING arm folder $d (gb16 / gb4 exist only after 2026-12-07)"; missing=$((missing+1)); continue; }
    for f in manifest.json beta.json summary.json; do
        if [[ -f "$d/$f" ]]; then add "$d/$f"; else echo "MISSING $d/$f"; missing=$((missing+1)); fi
    done
    [[ -f "$d/post/post_summary.json" ]] || { echo "MISSING $d/post/post_summary.json (post-processing not run?)"; missing=$((missing+1)); }
    while IFS= read -r f; do add "$f"; done < <(find "$d/post" -type f 2>/dev/null | sort)
done
echo "files added: $added, refused: $skipped, missing: $missing"
if (( ! dry )); then
    n=$(git diff --cached --name-only | grep -c -E "/chains/|warmup\.npz|seg_|state" || true)
    echo "staged raw-chain files (must be 0): $n"
    echo "staged size:"; git diff --cached --name-only | xargs -r du -ch | tail -1
fi
