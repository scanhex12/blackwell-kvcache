#!/usr/bin/env bash
# Checksums of data/ and the archive bw-data.tar (data/ only) for transfer to the Blackwell machine.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
(cd data && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS)
tar cf bw-data.tar --owner=0 --group=0 --numeric-owner data
ls -la bw-data.tar
sha256sum bw-data.tar
