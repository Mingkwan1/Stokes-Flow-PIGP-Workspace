#!/bin/sh
#PJM -L rscgrp=share
#PJM -L gpu=4
#PJM -L elapse=12:00:00
#PJM -g jh250081a
#PJM -j
#PJM -o logs/logs_20261126/%n.%j.out

export PATH="/work/jh250081a/n15005/local/bin:$PATH"
export UV_CACHE_DIR="/work/jh250081a/n15005/.cache/uv"
export UV_PYTHON_INSTALL_DIR="/work/jh250081a/n15005/.local/share/uv/python"
export UV_TOOL_DIR="/work/jh250081a/n15005/.local/share/uv/tools"

mkdir -p "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$UV_TOOL_DIR"

cd /work/jh250081a/n15005/Stokes-Flow-PIGP-Workspace

uv run python -u src/workspace/stokes_flow/3d_stokes_flow_pigp.py \