#!/usr/bin/env bash
# Create a private GitHub repo from this folder and push all 4 branches.
# Usage:  ./push_to_github.sh [repo-name]      (default: drone-sampler)
set -e
cd "$(dirname "$0")"
NAME=${1:-drone-sampler}
command -v gh >/dev/null || { echo "Install GitHub CLI first: brew install gh  (or sudo apt install gh)"; exit 1; }
gh auth status >/dev/null 2>&1 || gh auth login
gh repo create "$NAME" --private --source=. --remote=origin
git push -u origin main andrea felix alya
echo
echo "Done: $(gh repo view "$NAME" --json url -q .url)"
echo "Add teammates:  gh api -X PUT repos/:owner/$NAME/collaborators/<github-username>"
echo "Protect main:   GitHub > Settings > Branches > Add rule 'main' > Require a pull request"
