#!/usr/bin/env bash
# 一键启动：python3 run.sh  （或 bash run.sh）
cd "$(dirname "$0")"
exec env PORT="${PORT:-8000}" python3 -m server.main
