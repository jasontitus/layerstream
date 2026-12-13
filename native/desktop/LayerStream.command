#!/bin/sh
set -eu
repo="$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)"
python="$repo/.venv/bin/python"
if [ ! -x "$python" ]; then
  python=python3
fi
if [ "$#" -eq 0 ]; then
  set -- run
fi
exec "$python" -m layerstream.native_worker "$@"
