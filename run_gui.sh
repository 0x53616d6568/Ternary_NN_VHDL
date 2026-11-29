#!/usr/bin/env bash
# Launch the digit console with the project's Python environment.
#
# The GUI needs torch + torchvision for the live network preview. They are
# installed in /home/x/ternary-venv, a venv that inherits numpy / pyserial /
# Pillow / tkinter from the system Python.
#
# Usage:
#   ./run_gui.sh                                   # default model
#   ./run_gui.sh --model model/mnist_h32mild.pt
set -e

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="/home/x/ternary-venv"

if [ ! -x "$VENV/bin/python" ]; then
    echo "error: $VENV not found; run the setup steps first" >&2
    exit 1
fi

cd "$HERE"
exec "$VENV/bin/python" python/digit_console.py "$@"
