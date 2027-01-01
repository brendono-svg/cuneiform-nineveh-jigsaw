#!/usr/bin/env bash
# Regenerate everything the v9 indirect (+) / same-scribe (~) engine needs, from public sources.
#
#   scripts/regenerate_v9.sh                 # full run: data -> photos -> benchmark -> model -> sweeps -> viewer
#   FROM=train scripts/regenerate_v9.sh      # resume from a stage: data|photos|harvest|train|sweep|expand|desk
#   SKIP_PHOTOS=1 scripts/regenerate_v9.sh   # skip the ~3.6 GB photo download (results will differ)
#   PYTHON=.venv/bin/python scripts/regenerate_v9.sh
#
# Locations follow engine/jigsaw_paths.py (override with JIGSAW_DATA / JIGSAW_IMAGES / JIGSAW_WORK).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python3}"
FROM="${FROM:-data}"
STAGES=(data photos harvest train sweep expand desk)

eval "$("$PY" - <<'EOF'
import sys; sys.path.insert(0, 'engine')
import jigsaw_paths as p
for k in ('DATA_DIR', 'IMG_DIR', 'LEGACY_STATE', 'V9_RESULTS', 'SEED_DIR', 'WORK_DIR'):
    print(f'{k}="{getattr(p, k)}"')
EOF
)"

started=0
run_stage() {   # run_stage <name> -> 0 if this stage (or an earlier FROM) should run
  [[ "$1" == "$FROM" ]] && started=1
  [[ $started == 1 ]]
}
banner() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
[[ " ${STAGES[*]} " == *" $FROM "* ]] || { echo "FROM must be one of: ${STAGES[*]}"; exit 2; }

if run_stage data; then
  banner "1/7 eBL dump (Zenodo 10018951) + Kuyunjik SQLite"
  "$PY" scripts/fetch_ebl_dump.py
  [[ -f "$DATA_DIR/kuyunjik.sqlite" ]] || "$PY" scripts/build_kuyunjik_db.py

  banner "    installing seed eBL live-API caches (joins / notes snapshots used in the research runs)"
  install_seed() { mkdir -p "$(dirname "$2")"; [[ -f "$2" ]] || { cp "$1" "$2"; echo "  seeded $2"; }; }
  install_seed "$SEED_DIR/ebl_live_store_nb.json"   "$LEGACY_STATE/store_nb/ebl_live_cache.json"
  install_seed "$SEED_DIR/ebl_live_store_epic.json" "$LEGACY_STATE/store_epic/ebl_live_cache.json"
  install_seed "$SEED_DIR/ebl_live_v7_model.json"   "$LEGACY_STATE/v7_model/ebl_live_cache.json"
  install_seed "$SEED_DIR/ebl_live_v9.json"         "$V9_RESULTS/ebl_live_cache_v9.json"
fi

if run_stage photos; then
  if [[ "${SKIP_PHOTOS:-0}" == 1 ]]; then
    banner "2/7 photos: SKIPPED (scripts download missing benchmark/sweep photos on demand)"
  else
    banner "2/7 photo cache (exact v9 manifest: 2,883 photos, ~3.6 GB; resumable)"
    "$PY" scripts/fetch_photos.py --manifest "$SEED_DIR/photo_manifest.txt"
  fi
fi

cd "$ROOT/engine/v9_indirect"
if run_stage harvest; then banner "3/7 harvest ground truth: (+) pairs vs // parallel copies"; "$PY" harvest_indirect_gt.py; fi
if run_stage train;   then banner "4/7 train + OOF benchmark (expect AUC ~0.79, P@20 ~85%)"; "$PY" train_benchmark_indirect_v9.py; fi
if run_stage sweep;   then banner "5/7 v9.0 sweep (leads -> finalists + proof plates in work/scratch)"; "$PY" run_indirect_sweep_v9.py; fi
if run_stage expand;  then banner "6/7 v9.1 genre expansion sweep"; "$PY" run_indirect_expansion_v91.py; fi
if run_stage desk;    then
  banner "7/7 build viewer/nineveh_indirect_desk.html + unified viewer/nineveh_workbench.html"
  "$PY" build_indirect_desk_v9.py
  "$PY" "$ROOT/engine/build_unified_workbench.py"
fi

banner "done. Metrics: results/v9_indirect/v9_indirect_benchmark_metrics.json  Viewer: viewer/nineveh_workbench.html"
