#!/bin/bash
# Start SwarmCon with ngrok tunnel
# Usage: ./start_swarmcon_tunnel.sh
# Requires: NGROK_AUTHTOKEN env var or run: ngrok config add-authtoken YOUR_TOKEN

set -e
cd /home/coder
export PATH="/home/coder:$PATH"

# PID files for cleanup
APP_PIDFILE="/tmp/swarmcon_app.pid"
NGROK_PIDFILE="/tmp/swarmcon_ngrok.pid"

_resolve_ngrok_cmd() {
  if command -v ngrok >/dev/null 2>&1; then
    command -v ngrok
    return 0
  fi
  if [ -x "/home/coder/ngrok" ]; then
    echo "/home/coder/ngrok"
    return 0
  fi
  return 1
}

_start_with_tmux() {
  SESSION="swarmcon"
  TMUX_CMD="tmux -2"
  NGROK_CMD="$(_resolve_ngrok_cmd || true)"
  echo "Stopping existing training worker processes..."
  pkill -f "python3.10 train_worker.py" 2>/dev/null || true
  pkill -f "python3 train_worker.py" 2>/dev/null || true
  # Clean up local Ray worker processes so training does not continue in background.
  pkill -f "ray::" 2>/dev/null || true
  pkill -f "raylet" 2>/dev/null || true
  sleep 1
  $TMUX_CMD kill-session -t "$SESSION" 2>/dev/null || true
  $TMUX_CMD new-session -d -s "$SESSION" -n "app"
  # SWARMCON_TRAIN_HOST=localhost: run training via SSH so worker uses server GPU (fresh login env)
  $TMUX_CMD send-keys -t "$SESSION:app" "cd /home/coder && SWARMCON_TRAIN_HOST=localhost python3 run.py" C-m
  for i in {1..60}; do
    if curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:4000/ 2>/dev/null | grep -qE "200|302|301"; then
      echo "SwarmCon is up!"
      break
    fi
    sleep 2
  done
  if [ -n "$NGROK_CMD" ]; then
    $TMUX_CMD new-window -t "$SESSION" -n "tunnel"
    $TMUX_CMD send-keys -t "$SESSION:tunnel" "$NGROK_CMD http 4000" C-m
    sleep 5
    $TMUX_CMD capture-pane -t "$SESSION:tunnel" -p -S -30 2>/dev/null | grep -oE 'https://[a-zA-Z0-9-]+\.ngrok-free\.(dev|app)' | head -1 || true
    curl -s http://127.0.0.1:4040/api/tunnels 2>/dev/null | grep -oE 'https://[a-zA-Z0-9-]+\.ngrok-free\.(dev|app)' | head -1 || true
  else
    echo "ngrok not found. Skipping tunnel startup."
  fi
  echo ""
  echo "Attach: tmux attach -t $SESSION"
}

_start_without_tmux() {
  NGROK_CMD="$(_resolve_ngrok_cmd || true)"
  echo "Stopping existing training worker processes..."
  pkill -f "python3.10 train_worker.py" 2>/dev/null || true
  pkill -f "python3 train_worker.py" 2>/dev/null || true
  # Clean up local Ray worker processes so training does not continue in background.
  pkill -f "ray::" 2>/dev/null || true
  pkill -f "raylet" 2>/dev/null || true
  sleep 1
  # Kill any existing processes on our ports
  fuser -k 4000/tcp 2>/dev/null || true
  fuser -k 4040/tcp 2>/dev/null || true
  sleep 2

  echo "Starting SwarmCon app (port 4000)..."
  (cd /home/coder && SWARMCON_TRAIN_HOST=localhost python3 run.py) > /tmp/swarmcon_app.log 2>&1 &
  echo $! > "$APP_PIDFILE"

  echo "Waiting for SwarmCon to start (Ray init can take 30-60s)..."
  for i in {1..60}; do
    if curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:4000/ 2>/dev/null | grep -qE "200|302|301"; then
      echo "SwarmCon is up!"
      break
    fi
    sleep 2
  done

  if [ -n "$NGROK_CMD" ]; then
    echo "Starting ngrok tunnel (auto-restart on crash)..."
    (
      while true; do
        $NGROK_CMD http 4000 --log=stdout 2>&1 >> /tmp/swarmcon_ngrok.log
        echo "[$(date)] ngrok exited, restarting in 5s..." >> /tmp/swarmcon_ngrok.log
        sleep 5
      done
    ) &
    echo $! > "$NGROK_PIDFILE"

    sleep 5
    TUNNEL_URL=$(curl -s http://127.0.0.1:4040/api/tunnels 2>/dev/null | grep -oE 'https://[a-zA-Z0-9-]+\.ngrok-free\.(dev|app)' | head -1)
    if [ -n "$TUNNEL_URL" ]; then
      echo "Tunnel URL: $TUNNEL_URL"
    else
      echo "Tunnel starting... check http://127.0.0.1:4040 for status"
    fi
  else
    echo "ngrok not found. Skipping tunnel startup."
  fi
  echo ""
  if [ -n "$NGROK_CMD" ]; then
    echo "Logs: /tmp/swarmcon_app.log, /tmp/swarmcon_ngrok.log"
    echo "Stop: kill \$(cat $APP_PIDFILE) \$(cat $NGROK_PIDFILE)"
  else
    echo "Logs: /tmp/swarmcon_app.log"
    echo "Stop: kill \$(cat $APP_PIDFILE)"
  fi
}

if command -v tmux &>/dev/null; then
  _start_with_tmux
else
  echo "tmux not found, running in background..."
  _start_without_tmux
fi

echo ""
echo "=== SwarmCon + ngrok Tunnel Started ==="
echo "  - App: http://127.0.0.1:4000"
echo "  - ngrok dashboard: http://127.0.0.1:4040"
echo "  - Training runs on this server via SSH (SWARMCON_TRAIN_HOST=localhost)"
echo ""
echo "If ERR_SSL_PROTOCOL_ERROR in browser: try different network, incognito mode, or"
echo "  add header 'ngrok-skip-browser-warning: 1' (e.g. via ModHeader extension)"
echo ""
echo "If ngrok fails: set NGROK_AUTHTOKEN (get free token at https://dashboard.ngrok.com/signup)"
echo ""
