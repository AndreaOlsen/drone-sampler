#!/usr/bin/env bash
# One-time: create the GitHub repo and push all 4 branches.
# Usage: ./push_to_github.sh <repo-name>   (needs `gh auth login` done once)
set -e
NAME=${1:-drone-sampler}
gh repo create "$NAME" --private --source=. --remote=origin
git push -u origin main andrea felix alya
echo "Now add Felix and Alya: gh repo edit / Settings > Collaborators, and protect main:"
echo "  Settings > Branches > Add rule 'main' > Require pull request before merging"
