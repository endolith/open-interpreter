#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
REQUIREMENTS="$SCRIPT_DIR/oi-termux-requirements.txt"

if [ -z "${PREFIX:-}" ] || [ ! -d "${PREFIX:-}" ] || ! command -v pkg >/dev/null 2>&1; then
    echo "This installer is for Termux on Android. Run it inside a Termux session." >&2
    exit 1
fi

if [ ! -f "$REPO_ROOT/pyproject.toml" ]; then
    echo "Run this installer from an open-interpreter checkout (missing $REPO_ROOT/pyproject.toml)." >&2
    exit 1
fi

if [ ! -f "$REQUIREMENTS" ]; then
    echo "Missing requirements file: $REQUIREMENTS" >&2
    exit 1
fi

cd "$REPO_ROOT"

# litellm builds a Rust extension from source. Its release profile enables fat
# LTO and a single codegen unit, which is slow and memory-heavy enough to make
# Android kill Termux during the build. Use conservative defaults unless the
# caller overrides them.
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-1}"
export CARGO_PROFILE_RELEASE_LTO="${CARGO_PROFILE_RELEASE_LTO:-false}"
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS="${CARGO_PROFILE_RELEASE_CODEGEN_UNITS:-4}"

# Refresh package lists only. A full `pkg upgrade` changes the shared Termux
# environment for all installed tools, so the guide leaves that choice to the
# user before running this installer.
echo "Refreshing Termux package lists..."
pkg update -y

# These packages provide prebuilt native modules where Termux has them.
# The remaining tools are fallbacks for packages without Android wheels.
echo "Installing Termux packages..."
pkg install -y \
    git \
    python \
    python-pip \
    python-numpy \
    python-pillow \
    python-psutil \
    python-rpds-py \
    termux-api \
    clang \
    make \
    cmake \
    ninja \
    patchelf \
    pkg-config \
    rust \
    binutils \
    libzmq

# Keep the Termux-provided pip/setuptools/wheel helpers so setup does not
# mutate shared Python tooling before the application install completes.
echo "Installing Open Interpreter..."
python -m pip install -r "$REQUIREMENTS"

echo
echo "Installation complete."
echo "Set your model provider API key, for example:"
echo "  export OPENAI_API_KEY=\"<your-api-key>\""
echo "Then start Open Interpreter with:"
echo "  interpreter"
echo
echo "If you have not granted storage access yet, run: termux-setup-storage"
