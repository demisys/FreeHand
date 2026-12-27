"""The MCP server that Claude Code starts to reach Freehand's tools: it only passes messages to and from Freehand.

If Freehand is gone, Claude Code would tell the model that its tool failed and carry on without anyone watching, using
up the person's plan. So the relay then ends Claude Code and removes the folder it was given, which Freehand made for
this one connection. Standard library only; it runs as a script of its own
(in the desktop application, desktop/bundle_entry.py runs it).
"""
from __future__ import annotations

import contextlib
import os
import shutil
import signal
import socket
import sys
import threading


def main(folder: str) -> None:
    with socket.socket(socket.AF_UNIX) as channel:
        channel.connect(os.path.join(folder, "tools.sock"))
        source = channel.makefile("rb")
        # Freehand's first line: the process group it started Claude Code in. This process is in it, too, which helps if
        # Freehand is gone before it could say so.
        group = int(source.readline() or os.getpgrp())

        def forward() -> None:
            with contextlib.suppress(OSError):
                for line in sys.stdin.buffer:
                    channel.sendall(line)
                os._exit(0)                 # Claude Code is done with this server, or gone

        threading.Thread(target=forward, daemon=True).start()
        with contextlib.suppress(OSError):
            for line in source:
                sys.stdout.buffer.write(line)
                sys.stdout.buffer.flush()
        shutil.rmtree(folder, ignore_errors=True)       # first, because this process is in the group as well
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(group, signal.SIGKILL)


if __name__ == "__main__":
    main(sys.argv[1])
