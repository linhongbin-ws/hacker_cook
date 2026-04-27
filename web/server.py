"""web/server.py — 服务 ui.html 并提供 /action 接口。

启动::

    python web/server.py

访问 http://localhost:5000
"""

import subprocess
import sys
from pathlib import Path

from flask import Flask, jsonify, send_from_directory

ROOT = Path(__file__).resolve().parents[1]
app = Flask(__name__, static_folder=str(Path(__file__).parent))

# action_id -> 对应的 shell 命令参数列表
ACTIONS: dict[str, list[str]] = {
    "pour_wings": [
        sys.executable,
        str(ROOT / "controller" / "arm_recorder.py"),
        "--real", "--replay",
        str(ROOT / "data" / "03-pour_chicken.npy"),
    ],
    "open_lid": [
        sys.executable,
        str(ROOT / "controller" / "arm_recorder.py"),
        "--real", "--replay",
        str(ROOT / "data" / "02-zhuaguoding.npy"),
    ],
    "stir": [
        sys.executable,
        str(ROOT / "controller" / "arm_recorder.py"),
        "--real", "--replay",
        str(ROOT / "data" / "01-chaocai.npy"),
    ],
    "pour_egg": [
        sys.executable,
        str(ROOT / "controller" / "arm_recorder.py"),
        "--real", "--replay",
        str(ROOT / "data" / "04-pour-dan.npy"),
    ],
    "pour_rice": [
        sys.executable,
        str(ROOT / "controller" / "arm_recorder.py"),
        "--real", "--replay",
        str(ROOT / "data" / "05-pour-rice.npy"),
    ],
    "toss": [
        sys.executable,
        str(ROOT / "controller" / "arm_recorder.py"),
        "--real", "--replay",
        str(ROOT / "data" / "06-chao-long.npy"),
    ],
}

_action_proc: subprocess.Popen | None = None
_action_id: str | None = None


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "ui.html")


@app.post("/action/<action_id>")
def run_action(action_id: str):
    global _action_proc, _action_id

    if action_id not in ACTIONS:
        return jsonify(status="error", message=f"unknown action: {action_id}"), 404

    if _action_proc is not None and _action_proc.poll() is None:
        return jsonify(status="running", message="another action already in progress"), 409

    _action_proc = subprocess.Popen(ACTIONS[action_id], cwd=str(ROOT))
    _action_id = action_id
    return jsonify(status="started", action=action_id)


@app.get("/action/status")
def action_status():
    if _action_proc is None:
        return jsonify(status="idle")
    code = _action_proc.poll()
    if code is None:
        return jsonify(status="running", action=_action_id)
    return jsonify(status="done", action=_action_id, returncode=code)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
