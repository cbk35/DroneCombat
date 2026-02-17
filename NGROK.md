# ngrok Setup for SwarmCon

Expose SwarmCon (web app + SSH) with public URLs.

## Quick Start

1. **Install pyngrok** (already in requirements.txt):
   ```bash
   pip install pyngrok
   ```

2. **Get an authtoken** (free): https://dashboard.ngrok.com/signup

3. **Add your authtoken**:
   ```bash
   ngrok config add-authtoken YOUR_TOKEN
   ```
   Or: `export NGROK_AUTHTOKEN=YOUR_TOKEN`

4. **Start tunnels** (Terminal 1):
   ```bash
   python scripts/ngrok_tunnel.py
   ```

5. **Start SwarmCon** (Terminal 2):
   ```bash
   python run.py
   ```

You'll get two URLs:
- **Web app** – e.g. `https://abc123.ngrok-free.app` → SwarmCon UI
- **SSH** – e.g. `0.tcp.ngrok-free.app:12345` → `ssh -p 12345 user@0.tcp.ngrok-free.app`

## Custom Domain (Paid)

For a fixed domain instead of random URLs:

1. Reserve a domain at https://dashboard.ngrok.com/cloud-edge/domains
2. Edit `ngrok.yml` and uncomment/add the `domain` line under each tunnel
3. Point your DNS CNAME to the ngrok target shown in the dashboard
