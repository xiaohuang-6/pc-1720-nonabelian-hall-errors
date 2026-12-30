#!/usr/bin/env bash
set -euo pipefail

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export FLINT_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl_pc1720_$$"
mkdir -p "$MPLCONFIGDIR"
trap 'rm -rf "$MPLCONFIGDIR"' EXIT

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

echo "=== [1/7] Refuse python3 -O and PYTHONOPTIMIZE=1 (literal exit 2) ==="
set +e
python3 -B -O scripts/prove_theorem_1.py >/dev/null 2>&1
RC_O=$?
PYTHONOPTIMIZE=1 python3 -B scripts/prove_theorem_2.py >/dev/null 2>&1
RC_ENV=$?
set -e
echo "RC_OPT_FLAG=${RC_O} RC_PYTHONOPTIMIZE=${RC_ENV}"
test "$RC_O" -eq 2
test "$RC_ENV" -eq 2

echo "=== [2/7] Run Theorems 1-5 & Dynamic Literature Audit ==="
python3 -B scripts/prove_theorem_1.py
python3 -B scripts/prove_theorem_2.py
python3 -B scripts/prove_theorem_3.py
python3 -B scripts/prove_theorem_4.py
python3 -B scripts/prove_theorem_5.py
python3 -B scripts/audit_literature.py

echo "=== [3/7] Generate Figures ==="
python3 -B scripts/generate_figures.py

echo "=== [4/7] Compile & Run Zero-Warning ISO C++17 Cross-Check ==="
g++ -std=c++17 -O2 -Wall -Wextra -Werror cpp/crosscheck.cpp -o cpp/crosscheck
./cpp/crosscheck data/results_t5.json

echo "=== [5/7] Verify SHA-256 Manifest & Hygiene ==="
if [ "${WRITE_MANIFEST:-0}" = "1" ]; then
  python3 -B scripts/validate_and_manifest.py --write
fi
python3 -B scripts/validate_and_manifest.py

echo "=== [6/7] Run 39 Adversarial Tamper Tests ==="
python3 -B scripts/tamper_tests.py

echo "=== [7/7] Final Bytecode Clean Check ==="
PYC_FINAL=$(python3 -B -c "import pathlib; print(sum(1 for p in pathlib.Path('.').rglob('*.py[co]')))")
echo "PYC_FINAL=${PYC_FINAL}"
test "$PYC_FINAL" -eq 0
echo "VERIFY_SH_PASS"
