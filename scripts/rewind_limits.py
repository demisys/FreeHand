"""Limit generated Python and its children, not the benchmark controller or Claude Code."""
import os
import runpy
import sys


def limit_memory():
    if sys.platform == "linux":
        import resource

        # A generated check once consumed 18 GiB before its timeout. Keep stricter inherited limits.
        limit = 1024 ** 3
        current = resource.getrlimit(resource.RLIMIT_AS)
        bounded = tuple(limit if n == resource.RLIM_INFINITY else min(n, limit) for n in current)
        resource.setrlimit(resource.RLIMIT_AS, bounded)


def Context():
    # Freehand loads FREEHAND_CONTEXT in each new interpreter before the first cell, including after resets.
    limit_memory()
    path = os.environ.pop("BENCHMARK_CONTEXT")
    os.environ["FREEHAND_CONTEXT"] = path
    return runpy.run_path(path)["Context"]()


if __name__ == "__main__":
    # The other tool server and the hidden graders execute generated code too. Apply the limit in the
    # child before importing that code, without a preexec_fn in a multithreaded parent.
    limit_memory()
    os.execv(sys.argv[1], sys.argv[1:])
