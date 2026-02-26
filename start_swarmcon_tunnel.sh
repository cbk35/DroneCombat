#!/bin/bash
# Start SwarmCon in tmux with ngrok tunnel
# Usage: ./start_swarmcon_tunnel.sh
# Requires: NGROK_AUTHTOKEN env var or run: ngrok config add-authtoken YOUR_TOKEN

set -e
cd /home/coder

SESSION="swarmcon"
TMUX_CMD="tmux -2"

# Kill existing session if present
$TMUX_CMD kill-session -t "$SESSION" 2>/dev/null || true

# Create new session with first window for the app
$TMUX_CMD new-session -d -s "$SESSION" -n "app"
$TMUX_CMD send-keys -t "$SESSION:app" "cd /home/coder && python3 run.py" C-m

# Wait for app to bind to port 4000 (Ray init can take 30-60s)
echo "Waiting for SwarmCon to start on port 4000 (may take up to 2 min)..."
for i in {1..60}; do
  if curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:4000/ 2>/dev/null | grep -qE "200|302|301"; then
    echo "SwarmCon is up!"
    break
  fi
  sleep 2
done

# Create second window for ngrok tunnel
$TMUX_CMD new-window -t "$SESSION" -n "tunnel"
$TMUX_CMD send-keys -t "$SESSION:tunnel" "cd /home/coder && ./ngrok http 4000" C-m

# Wait for tunnel URL to appear
sleep 5
$TMUX_CMD capture-pane -t "$SESSION:tunnel" -p -S -30 2>/dev/null | grep -oE 'https://[a-zA-Z0-9-]+\.ngrok-free\.(dev|app)' | head -1 || true
# Also try ngrok local API for the URL
curl -s http://127.0.0.1:4040/api/tunnels 2>/dev/null | grep -oE 'https://[a-zA-Z0-9-]+\.ngrok-free\.(dev|app)' | head -1 || true

echo ""
echo "=== SwarmCon + ngrok Tunnel Started ==="
echo "Attach to tmux: tmux attach -t $SESSION"
echo "  - Window 'app': SwarmCon server (port 4000)"
echo "  - Window 'tunnel': ngrok - public URL is https://xxx.ngrok-free.dev (or .app)"
echo ""
echo "If ngrok fails: set NGROK_AUTHTOKEN (get free token at https://dashboard.ngrok.com/signup)"
echo ""
