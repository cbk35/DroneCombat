#!/usr/bin/env bash
set -euo pipefail

SESSION="swarmcon"
PROJECT_DIR="/home/coder/SwarmCon"
SERVER_CMD="SWARMCON_SKIP_STALE_WORKER_KILL=1 python3.10 run.py"
WORKER_MODE="${SWARMCON_WORKER_MODE:-local}"
NUM_ENV_RUNNERS_DEFAULT="0"
if [[ "${WORKER_MODE}" == "remote" ]]; then
  NUM_ENV_RUNNERS_DEFAULT="2"
fi
NUM_ENV_RUNNERS="${SWARMCON_NUM_ENV_RUNNERS:-$NUM_ENV_RUNNERS_DEFAULT}"
WORKER_CMD="SWARMCON_DATA_DIR=\"/home/coder/SwarmCon\" SWARMCON_TEAM_SIZE=10 SWARMCON_MAX_STEPS=500 SWARMCON_WORKER_MODE=\"${WORKER_MODE}\" SWARMCON_NUM_ENV_RUNNERS=\"${NUM_ENV_RUNNERS}\" SWARMCON_FORCE_FRESH_START=1 python3.10 train_worker.py"
START_NGROK="${SWARMCON_START_NGROK:-1}"
NGROK_TARGET="${SWARMCON_NGROK_TARGET:-4000}"
NGROK_RESERVED_URL="${SWARMCON_NGROK_URL:-}"

resolve_ngrok_cmd() {
  if command -v ngrok >/dev/null 2>&1; then
    command -v ngrok
    return 0
  fi
  if [ -x "/home/coder/.local/bin/ngrok" ]; then
    echo "/home/coder/.local/bin/ngrok"
    return 0
  fi
  if [ -x "/home/coder/ngrok" ]; then
    echo "/home/coder/ngrok"
    return 0
  fi
  return 1
}

kill_stale_swarmcon_procs() {
  python3.10 - <<'PY'
import os
import signal

targets = ("run.py", "train_worker.py")
killed = []
for pid in os.listdir("/proc"):
    if not pid.isdigit():
        continue
    p = int(pid)
    if p == os.getpid():
        continue
    cmdline_path = f"/proc/{pid}/cmdline"
    try:
        raw = open(cmdline_path, "rb").read()
    except Exception:
        continue
    cmd = raw.decode(errors="ignore").replace("\x00", " ").strip()
    if not cmd or "/home/coder/SwarmCon" not in cmd:
        continue
    if not any(t in cmd for t in targets):
        continue
    try:
        os.kill(p, signal.SIGTERM)
        killed.append((p, cmd))
    except ProcessLookupError:
        pass
    except Exception:
        pass

if killed:
    print(f"[stack] terminated stale processes: {len(killed)}")
    for p, cmd in killed:
        print(f"  - pid={p} cmd={cmd[:140]}")
else:
    print("[stack] no stale run.py/train_worker.py processes found")
PY
}

wipe_training_state() {
  local files=(
    "${PROJECT_DIR}/train_weights.pkl"
    "${PROJECT_DIR}/train_weights_best.pkl"
    "${PROJECT_DIR}/train_progress.json"
    "${PROJECT_DIR}/train_progress.lock"
    "${PROJECT_DIR}/train_episode_kpis.jsonl"
    "${PROJECT_DIR}/train_stop.flag"
    "${PROJECT_DIR}/train_canceled.flag"
    "${PROJECT_DIR}/train_curriculum.json"
  )
  local removed=0
  for f in "${files[@]}"; do
    if [[ -e "${f}" ]]; then
      rm -f "${f}"
      removed=$((removed + 1))
    fi
  done
  echo "[stack] wiped training state (${removed} files removed)"
}

wait_for_health() {
  python3.10 - <<'PY'
import time
import urllib.request

url = "http://127.0.0.1:4000/health"
deadline = time.time() + 40
ok = False
while time.time() < deadline:
    try:
        with urllib.request.urlopen(url, timeout=2) as r:
            if r.status == 200:
                ok = True
                break
    except Exception:
        pass
    time.sleep(1.0)
print("[stack] health:", "ok" if ok else "failed")
if not ok:
    raise SystemExit(1)
PY
}

wait_for_tunnel() {
  python3.10 - <<'PY'
import json
import time
import urllib.request

url = "http://127.0.0.1:4040/api/tunnels"
deadline = time.time() + 25
tunnel_url = ""
while time.time() < deadline:
    try:
        with urllib.request.urlopen(url, timeout=2) as r:
            data = json.loads(r.read().decode("utf-8", errors="ignore"))
        tunnels = data.get("tunnels") or []
        for t in tunnels:
            u = str(t.get("public_url") or "")
            if u.startswith("https://"):
                tunnel_url = u
                break
        if tunnel_url:
            break
    except Exception:
        pass
    time.sleep(1.0)

if tunnel_url:
    print(f"[stack] ngrok: {tunnel_url}")
else:
    print("[stack] ngrok: failed to come online")
    raise SystemExit(1)
PY
}

echo "[stack] restarting SwarmCon stack in tmux session '${SESSION}'"
echo "[stack] worker mode=${WORKER_MODE} num_env_runners=${NUM_ENV_RUNNERS}"
kill_stale_swarmcon_procs
wipe_training_state

tmux kill-session -t "${SESSION}" 2>/dev/null || true
tmux new-session -d -s "${SESSION}" -n app -c "${PROJECT_DIR}"
SERVER_PANE_ID="$(tmux display-message -p -t "${SESSION}:app" "#{pane_id}")"
tmux send-keys -t "${SERVER_PANE_ID}" "${SERVER_CMD}" C-m
WORKER_PANE_ID="$(tmux split-window -h -t "${SERVER_PANE_ID}" -c "${PROJECT_DIR}" -P -F "#{pane_id}")"
tmux send-keys -t "${WORKER_PANE_ID}" "${WORKER_CMD}" C-m
tmux select-pane -t "${SERVER_PANE_ID}"

wait_for_health

if [[ "${START_NGROK}" == "1" ]]; then
  NGROK_CMD="$(resolve_ngrok_cmd || true)"
  if [[ -n "${NGROK_CMD}" ]]; then
    tmux new-window -t "${SESSION}" -n tunnel -c "${PROJECT_DIR}"
    if [[ -n "${NGROK_RESERVED_URL}" ]]; then
      TUNNEL_CMD="${NGROK_CMD} http ${NGROK_TARGET} --url=${NGROK_RESERVED_URL}"
    else
      TUNNEL_CMD="${NGROK_CMD} http ${NGROK_TARGET}"
    fi
    tmux send-keys -t "${SESSION}:tunnel" "${TUNNEL_CMD}" C-m
    wait_for_tunnel
  else
    echo "[stack] ngrok binary not found; skipping tunnel startup"
  fi
else
  echo "[stack] ngrok startup disabled (SWARMCON_START_NGROK=${START_NGROK})"
fi

echo "[stack] active tmux panes:"
tmux list-panes -a -F '  - session=#{session_name} window=#{window_name} pane=#{pane_index} pid=#{pane_pid} cmd=#{pane_current_command} path=#{pane_current_path}' | grep "^  - session=${SESSION} "
echo "[stack] attach with: tmux attach -t ${SESSION}"
