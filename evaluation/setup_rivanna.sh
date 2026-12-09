#!/bin/bash
# Run on a Rivanna login node from the shared repository.
set -euo pipefail
TEAM_ROOT="${TEAM_ROOT:-/standard/mlia/MLIA-NVAE-2026}"
ENV_PREFIX="${ENV_PREFIX:-$TEAM_ROOT/envs/nvae-eval}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
module load miniforge
mkdir -p "$TEAM_ROOT/envs" "$TEAM_ROOT/assets"
if [ ! -x "$ENV_PREFIX/bin/python" ]; then
    conda create --yes --prefix "$ENV_PREFIX" python=3.11
fi
PYTHON="$ENV_PREFIX/bin/python"
# Use the CUDA 12.6 build, as in the team's working training setup.
"$PYTHON" -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
"$PYTHON" -m pip install -r "$SCRIPT_DIR/requirements.txt"
# Download on the login node so the GPU job can work offline.
"$PYTHON" - "$TEAM_ROOT/assets/inception-v3.pth" <<'PY'
import hashlib
from pathlib import Path
import sys
import urllib.request
target = Path(sys.argv[1])
expected = "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2"
url = "https://github.com/toshas/torch-fidelity/releases/download/v0.2.0/weights-inception-2015-12-05-6726825d.pth"
if not target.exists():
    temporary = target.with_suffix(".download")
    urllib.request.urlretrieve(url, temporary)
    if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected:
        raise RuntimeError("Downloaded Inception weights have an unexpected checksum")
    temporary.replace(target)
if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
    raise RuntimeError("Existing shared Inception weights have an unexpected checksum")
print("Verified shared weights", target)
PY
"$PYTHON" -m pip check
# Conda package modes can mask the team's inherited named-user ACL entries.
# Restore read/execute access through that existing ACL for shared execution.
chmod -R g+rX "$ENV_PREFIX"
# The parent-folder owner may be absent from its own default named-user ACL.
TEAM_OWNER="$(stat -c '%U' "$TEAM_ROOT")"
setfacl -Rn -m "u:$TEAM_OWNER:rX" "$ENV_PREFIX" "$TEAM_ROOT/assets"
echo "Shared evaluation environment ready at $ENV_PREFIX"
