#!/bin/bash
# Setup SwarmCon from your GitHub repository instead of uploaded files.
#
# Usage:
#   ./setup_from_github.sh                    # uses GITHUB_REPO env or github_repo.txt
#   ./setup_from_github.sh owner/repo         # e.g. myuser/SwarmCon
#   GITHUB_REPO=myuser/SwarmCon ./setup_from_github.sh
#
# The script clones your repo into the project directory and installs dependencies.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_DIR="$SCRIPT_DIR"
CONFIG_FILE="$SCRIPT_DIR/github_repo.txt"

# Resolve repo: CLI arg > env > config file
REPO="${1:-${GITHUB_REPO:-}}"
if [ -z "$REPO" ] && [ -f "$CONFIG_FILE" ]; then
  REPO=$(cat "$CONFIG_FILE" | tr -d '[:space:]')
fi

if [ -z "$REPO" ]; then
  echo "Usage: $0 [owner/repo]"
  echo "  or:  GITHUB_REPO=owner/repo $0"
  echo "  or:  echo 'owner/repo' > github_repo.txt && $0"
  echo ""
  echo "Example: $0 myusername/SwarmCon"
  exit 1
fi

# Normalize: accept full URL or owner/repo
if [[ "$REPO" == https://github.com/* ]]; then
  REPO="${REPO#https://github.com/}"
  REPO="${REPO%.git}"
fi
if [[ "$REPO" == git@github.com:* ]]; then
  REPO="${REPO#git@github.com:}"
  REPO="${REPO%.git}"
fi

echo "Fetching https://github.com/$REPO into $TARGET_DIR..."

# Clone or download into a temp dir
TMP_CLONE=$(mktemp -d)
trap "rm -rf $TMP_CLONE" EXIT

# Build clone URL: use GITHUB_TOKEN for private repos (create at https://github.com/settings/tokens)
CLONE_URL="https://github.com/$REPO.git"
if [ -n "${GITHUB_TOKEN:-}" ]; then
  CLONE_URL="https://x-access-token:${GITHUB_TOKEN}@github.com/$REPO.git"
  echo "Using GitHub token for authentication."
fi

# Try git clone first; if it fails (e.g. no auth), try ZIP download for public repos only
if GIT_TERMINAL_PROMPT=0 GIT_ASKPASS= git clone --depth 1 "$CLONE_URL" "$TMP_CLONE" 2>/dev/null; then
  echo "Cloned via git."
else
  echo "Git clone failed. Trying ZIP download..."
  ZIP_URL_PREFIX="https://github.com/$REPO/archive/refs/heads"
  [ -n "${GITHUB_TOKEN:-}" ] && ZIP_URL_PREFIX="https://x-access-token:${GITHUB_TOKEN}@github.com/$REPO/archive/refs/heads"
  for BRANCH in main master; do
    if curl -sL -o "$TMP_CLONE/repo.zip" "$ZIP_URL_PREFIX/$BRANCH.zip" && [ -s "$TMP_CLONE/repo.zip" ] && ! grep -q "Not Found" "$TMP_CLONE/repo.zip" 2>/dev/null; then
      (cd "$TMP_CLONE" && unzip -q repo.zip && mv "${REPO##*/}-$BRANCH"/* . 2>/dev/null; mv "${REPO##*/}-$BRANCH"/.[!.]* . 2>/dev/null; rm -rf "${REPO##*/}-$BRANCH" repo.zip)
      echo "Downloaded via ZIP (branch: $BRANCH)."
      break
    fi
  done
  if [ ! -f "$TMP_CLONE/run.py" ] && [ ! -f "$TMP_CLONE/requirements.txt" ]; then
    echo "Error: Could not fetch repo."
    echo "  For private repos: create a token at https://github.com/settings/tokens"
    echo "  Then run: GITHUB_TOKEN=your_token ./setup_from_github.sh"
    exit 1
  fi
fi

# Replace project files with cloned contents
cd "$TARGET_DIR"
# Remove existing project dirs/files (preserve this script and config)
for d in app env models scripts; do rm -rf "$TARGET_DIR/$d"; done
for f in train_worker.py run.py requirements.txt; do rm -f "$TARGET_DIR/$f"; done

# Copy cloned contents
cp -r "$TMP_CLONE"/* "$TARGET_DIR/"
for f in "$TMP_CLONE"/.[!.]*; do
  [ -e "$f" ] && cp -r "$f" "$TARGET_DIR/"
done 2>/dev/null || true

# Save repo for future runs
echo "$REPO" > "$CONFIG_FILE"

echo "Installing dependencies..."
pip install -r "$TARGET_DIR/requirements.txt" -q

echo "Done. Your project is now using GitHub repo: $REPO"
echo "Run: python run.py"
