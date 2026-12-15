# -*- coding: utf-8 -*-
"""
独立后台运行器：用 DETACHED_PROCESS 启动指定脚本，完全脱离终端会话。
用法： python _run_detached.py <script.py> <logfile>
输出重定向到 logfile（UTF-8）。子进程独立运行，不受启动终端生命周期影响。
"""
import sys
import os
import subprocess

PY = r"E:\miniForge\envs\sunpy\python.exe"


def main():
    if len(sys.argv) < 3:
        print("用法: python _run_detached.py <script.py> <logfile>")
        sys.exit(1)
    script = sys.argv[1]
    logfile = sys.argv[2]
    workdir = os.path.dirname(os.path.abspath(__file__))

    # 组合为 cmd 重定向（确保 stdout+stderr 都进日志）
    cmd = f'"{PY}" "{script}" > "{logfile}" 2>&1'
    DETACHED = 0x00000008          # DETACHED_PROCESS
    NEWGRP = 0x00000200            # CREATE_NEW_PROCESS_GROUP
    p = subprocess.Popen(
        cmd, shell=True, cwd=workdir,
        creationflags=DETACHED | NEWGRP,
        close_fds=True,
        stdin=subprocess.DEVNULL,
    )
    print(f"已独立启动: {script}  PID={p.pid}  日志={logfile}")


if __name__ == "__main__":
    main()
