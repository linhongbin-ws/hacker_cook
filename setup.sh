#!/usr/bin/env bash
# One-time setup for Orbbec Gemini2 on Ubuntu 22.04
set -euo pipefail

echo "==> Installing udev rules for Orbbec USB cameras…"
# Grab the latest pyorbbecsdk scripts from PyPI install location
RULES_SCRIPT="$(python3 -c "import pyorbbecsdk, os; print(os.path.join(os.path.dirname(pyorbbecsdk.__file__), 'scripts', 'env_setup', 'install_udev_rules.sh'))" 2>/dev/null || true)"

if [[ -f "$RULES_SCRIPT" ]]; then
    sudo chmod +x "$RULES_SCRIPT"
    sudo bash "$RULES_SCRIPT"
    sudo udevadm control --reload
    sudo udevadm trigger
    echo "    udev rules installed."
else
    echo "    [WARN] Could not find install_udev_rules.sh automatically."
    echo "    Clone https://github.com/orbbec/pyorbbecsdk and run:"
    echo "      sudo bash pyorbbecsdk/scripts/env_setup/install_udev_rules.sh"
fi

echo "==> Installing Python dependencies…"
pip3 install -r requirements.txt

echo ""
echo "Setup complete. Plug in the Gemini2, then run:"
echo "  python3 examples/view_rgbd.py"
echo "  python3 examples/save_pointcloud.py"
echo "  python3 examples/view_pointcloud.py"
