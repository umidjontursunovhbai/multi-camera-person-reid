#!/usr/bin/env bash
# Set up the GPU env on Ubuntu and (optionally) fetch WILDTRACK.
# Usage: scripts/setup_ubuntu.sh [--data]
set -euo pipefail
cd "$(dirname "$0")/.."

command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

uv venv --python 3.11 .venv
uv pip install --python .venv torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv -e ".[dev]"
.venv/bin/python -c "import torch; print('CUDA:', torch.cuda.is_available())"

[[ "${1:-}" == "--data" ]] || exit 0

# WILDTRACK, about 6.8 GB zip, 14 GB unzipped. Parallel ranges because
# the EPFL server is slow on a single connection.
URL=https://documents.epfl.ch/groups/c/cv/cvlab-unit/www/data/Wildtrack/Wildtrack_dataset_full.zip
SIZE=6807496358
N=32
mkdir -p data/wildtrack && cd data/wildtrack
if [[ "$(stat -c %s Wildtrack_dataset_full.zip 2>/dev/null || echo 0)" != "$SIZE" ]]; then
  S=$(( (SIZE + N - 1) / N ))
  for i in $(seq 0 $((N - 1))); do
    a=$((i * S)); b=$((a + S - 1)); (( b >= SIZE )) && b=$((SIZE - 1))
    p=$(printf part%02d "$i")
    (
      until [[ "$(stat -c %s "$p" 2>/dev/null || echo 0)" -eq $((b - a + 1)) ]]; do
        o=$(stat -c %s "$p" 2>/dev/null || echo 0)
        curl -sSL -r $((a + o))-"$b" "$URL" >> "$p" || sleep 2
      done
    ) &
  done
  wait
  cat part?? > Wildtrack_dataset_full.zip && rm part??
fi

# The archive has 32-bit offsets past 4 GB, so unzip fails. Fix offsets on the fly.
python3 -I - Wildtrack_dataset_full.zip <<'PY'
import struct, sys, zipfile
z = zipfile.ZipFile(sys.argv[1]); f = z.fp
for zi in z.infolist():
    off = zi.header_offset % (1 << 32)
    while True:
        f.seek(off); h = f.read(30)
        if h[:4] == b"PK\x03\x04" and f.read(struct.unpack("<H", h[26:28])[0]) == zi.orig_filename.encode():
            break
        off += 1 << 32
    zi.header_offset = off; zi._end_offset = None
    z.extract(zi, ".")
PY
echo "WILDTRACK ready in data/wildtrack/Wildtrack_dataset"
