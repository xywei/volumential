"""Check that PoCL's CPU workers have the stack a large work-group needs.

usage:
    python check_pocl_worker_stack.py control [PID_FILE]
    $PY_EXE check_pocl_worker_stack.py

The kernel below keeps 8 KiB of private data per work-item across a barrier,
so PoCL holds one copy per work-item, 1 MiB for a work-group of 128, on the
stack of the worker thread that runs the group.  On macOS PoCL's workers get
512 KiB unless .github/scripts/macos_thread_stack.c gives them more.

``control`` runs the kernel in a child process with the default stack and
reports whether it still crashes, that is, whether the interposer is still
needed; it never fails.  It writes the child's pid to PID_FILE, if given, so
that the crash report of the control can be told from the test run's.
Without an argument, run under the wrapper that
loads the interposer, it runs the kernel in this process and fails (or
crashes) if the workers' stacks are too small, and it fails if
DYLD_INSERT_LIBRARIES reached this process's environment, which every
subprocess would inherit.  PYOPENCL_CTX selects the device.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np

import pyopencl as cl


LOCAL_SIZE = 128
PRIVATE_DOUBLES = 1024  # 8 KiB per work-item, 1 MiB per work-group

SOURCE = f"""
kernel void big_private(global double *out)
{{
    double a[{PRIVATE_DOUBLES}];
    int lid = get_local_id(0);
    for (int i = 0; i < {PRIVATE_DOUBLES}; ++i)
        a[i] = lid + i;
    barrier(CLK_LOCAL_MEM_FENCE);
    double s = 0;
    for (int i = 0; i < {PRIVATE_DOUBLES}; ++i)
        s += a[(7 * i + lid) % {PRIVATE_DOUBLES}];
    out[get_global_id(0)] = s;
}}
"""


def run_kernel() -> None:
    ctx = cl.create_some_context(interactive=False)
    queue = cl.CommandQueue(ctx)
    program = cl.Program(ctx, SOURCE).build()
    n = 4 * LOCAL_SIZE
    out = np.empty(n, np.float64)
    buf = cl.Buffer(ctx, cl.mem_flags.WRITE_ONLY, out.nbytes)
    program.big_private(queue, (n,), (LOCAL_SIZE,), buf)
    cl.enqueue_copy(queue, out, buf)
    queue.finish()
    # 7 is prime to PRIVATE_DOUBLES, so each work-item sums all of its a[].
    lid = np.arange(n) % LOCAL_SIZE
    expected = PRIVATE_DOUBLES * lid + PRIVATE_DOUBLES * (PRIVATE_DOUBLES - 1) / 2
    if not np.array_equal(out, expected):
        raise SystemExit("big_private computed wrong values")


def control(pid_file: str | None) -> None:
    env = {k: v for k, v in os.environ.items() if k != "DYLD_INSERT_LIBRARIES"}
    child = subprocess.Popen(
        [sys.executable, __file__, "kernel"], env=env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if pid_file:
        # So that macos_crash_reports.py can leave this crash out.
        Path(pid_file).write_text(f"{child.pid}\n")
    try:
        _, stderr = child.communicate(timeout=600)
    except subprocess.TimeoutExpired:
        child.kill()
        child.communicate()
        print("control: the 1 MiB work-group hung with the default thread "
              "stack; the interposer is still needed")
        return
    if child.returncode == 0:
        print("::notice::control: a 1 MiB work-group ran on PoCL's workers "
              "with the default thread stack; the thread-stack interposer "
              "may no longer be needed")
    elif child.returncode < 0:
        try:
            name = signal.Signals(-child.returncode).name
        except ValueError:
            name = f"signal {-child.returncode}"
        print(f"control: with the default thread stack the 1 MiB work-group "
              f"crashed ({name}); as expected, the interposer is still needed")
    else:
        # An error, not a crash: it says nothing about the stack.
        tail = "\n".join(stderr.splitlines()[-20:])
        print(f"::warning::control: the kernel failed without crashing "
              f"(exit {child.returncode}), so the control is void; its "
              f"output:\n{tail}")


def main() -> None:
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    if arg == "kernel":
        run_kernel()
    elif arg == "control":
        control(sys.argv[2] if len(sys.argv) > 2 else None)
    elif not arg:
        if "DYLD_INSERT_LIBRARIES" in os.environ:
            raise SystemExit("DYLD_INSERT_LIBRARIES is in Python's environment, "
                             "so every subprocess would inherit it")
        print("running a work-group that needs 1 MiB of worker stack ...",
              flush=True)
        run_kernel()
        print("ok: PoCL's workers have the stack it needs")
    else:
        raise SystemExit(f"unknown argument {arg!r}")


if __name__ == "__main__":
    main()
