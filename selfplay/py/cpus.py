"""The number of CPUs this process may use: a container's CPU quota (cgroups), not the host's core count.

os.cpu_count() reports every core of the host, which in a rented container (vast.ai: 16 cores of a 128-core server) starts
8x too many workers. The quota (cgroup v2 cpu.max, or v1 cpu.cfs_quota_us / cpu.cfs_period_us) and the CPU affinity mask
both bound it; the smallest wins.
"""
from __future__ import annotations

import math
import os


def available_cpus() -> int:
    limits = [os.cpu_count() or 1]
    if hasattr(os, "sched_getaffinity"):
        limits.append(len(os.sched_getaffinity(0)))
    try:  # cgroup v2: "<quota> <period>" or "max <period>"
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if quota != "max":
            limits.append(math.ceil(int(quota) / int(period)))
    except (OSError, ValueError):
        pass
    try:  # cgroup v1
        quota = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
        period = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
        if quota > 0 and period > 0:
            limits.append(math.ceil(quota / period))
    except (OSError, ValueError):
        pass
    return max(1, min(limits))


if __name__ == "__main__":
    print(available_cpus())
