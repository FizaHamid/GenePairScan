#!/usr/bin/env bash
# Downloads the trained GenePairScan models into Models/
# Edit URL after you upload GenePairScan_models.tar.gz to a GitHub Release (or Zenodo).
set -euo pipefail
URL="https://github.com/<your-username>/GenePairScan/releases/download/v1.0.0/GenePairScan_models.tar.gz"
cd "$(dirname "$0")/.."
mkdir -p Models
echo "Downloading models from $URL ..."
curl -L --fail -o /tmp/GenePairScan_models.tar.gz "$URL"
tar -xzf /tmp/GenePairScan_models.tar.gz -C Models
rm -f /tmp/GenePairScan_models.tar.gz
echo "Done:"; ls Models
