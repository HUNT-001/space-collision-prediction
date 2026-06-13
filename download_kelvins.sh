#!/usr/bin/env bash
# Download the full ESA Kelvins Collision Avoidance Challenge dataset.
# Official source: Zenodo record 4463683 (CC-BY-4.0).
# Run this on your own machine (WSL2 is fine) — it has internet access to Zenodo.
set -euo pipefail

URL="https://zenodo.org/records/4463683/files/Collision%20Avoidance%20Challenge%20-%20Dataset.zip?download=1"
OUT="kelvins_dataset.zip"
EXPECTED_MD5="d19dc8875229f2f6893253c38adddc87"
DEST="kelvins_data"

echo ">> Downloading (~221 MB)..."
curl -L --fail --retry 3 -o "$OUT" "$URL"

echo ">> Verifying MD5..."
GOT=$(md5sum "$OUT" | awk '{print $1}')
if [ "$GOT" != "$EXPECTED_MD5" ]; then
  echo "!! MD5 mismatch: got $GOT, expected $EXPECTED_MD5" >&2
  echo "   The download may be corrupt — re-run." >&2
  exit 1
fi
echo "   MD5 OK."

echo ">> Unzipping into $DEST/ ..."
mkdir -p "$DEST"
unzip -o -q "$OUT" -d "$DEST"

echo ">> Done. Contents:"
find "$DEST" -maxdepth 2 -type f -printf '   %p  (%s bytes)\n'

cat <<'NOTE'

The files you want for modeling are train_data.csv and test_data.csv.
Sanity-check them with:   python kelvins_loader.py kelvins_data/.../train_data.csv

If Zenodo is slow, the same data is mirrored on Kaggle:
   kaggle datasets download -d shadmanrohan/collisionavoidancechallenge
NOTE
