# Using Your GitHub Repository as the Codebase

Instead of the files uploaded to this server, you can use your GitHub repository as the project source.

## Sign in for private repos

To clone a **private** repo, use a Personal Access Token:

1. Go to **https://github.com/settings/tokens**
2. Click **Generate new token** → **Generate new token (classic)**
3. Give it a name (e.g. "SwarmCon Coder"), check **repo** scope
4. Generate and copy the token (you won’t see it again)

Then run:

```bash
GITHUB_TOKEN=ghp_your_token_here ./setup_from_github.sh
```

To avoid typing it each time, add to `~/.bashrc` or run:

```bash
export GITHUB_TOKEN=ghp_your_token_here
./setup_from_github.sh
```

## Quick setup

1. **Make the script executable** (if needed):
   ```bash
   chmod +x setup_from_github.sh
   ```

2. **Run with your repo** (replace with your actual GitHub repo):
   ```bash
   ./setup_from_github.sh your-username/your-repo
   ```

   For private repos, include your token:
   ```bash
   GITHUB_TOKEN=ghp_xxx ./setup_from_github.sh cbk35/SwarmCon
   ```

3. **Save your repo for future runs** – create `github_repo.txt`:
   ```bash
   echo "cbk35/SwarmCon" > github_repo.txt
   GITHUB_TOKEN=ghp_xxx ./setup_from_github.sh
   ```

4. **Start the app**:
   ```bash
   python run.py
   ```

## What it does

- Clones your GitHub repository (uses `GITHUB_TOKEN` for private repos)
- Replaces the current project files with the cloned code
- Installs dependencies from `requirements.txt`
- Stores your repo in `github_repo.txt` so you can re-run the script later to pull updates

## Updating from GitHub

To pull the latest changes from your repo:

```bash
GITHUB_TOKEN=ghp_xxx ./setup_from_github.sh
```
