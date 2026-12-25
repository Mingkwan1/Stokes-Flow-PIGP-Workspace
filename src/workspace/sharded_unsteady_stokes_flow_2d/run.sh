#!/bin/sh
#PJM -L rscgrp=share-debug
#PJM -L gpu=1
#PJM -L elapse=0:30:00
#PJM -g jh250081a
#PJM -j
#PJM -o logs/logs_20261224/%n.%j.out

export PATH="/work/jh250081a/n15005/local/bin:$PATH"
export UV_CACHE_DIR="/work/jh250081a/n15005/.cache/uv"
export UV_PYTHON_INSTALL_DIR="/work/jh250081a/n15005/.local/share/uv/python"
export UV_TOOL_DIR="/work/jh250081a/n15005/.local/share/uv/tools"

export MPLCONFIGDIR=/tmp/mpl_$PJM_JOBID
mkdir -p $MPLCONFIGDIR

mkdir -p "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$UV_TOOL_DIR"

nvidia-smi

cd /work/jh250081a/n15005/Stokes-Flow-PIGP-Workspace/src/workspace/sharded_unsteady_stokes_flow_2d

uv run python main.py --n_iter 4000