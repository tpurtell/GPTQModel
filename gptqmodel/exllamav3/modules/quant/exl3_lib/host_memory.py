"""Process-local admission for EXL3 host-offloaded projection scratch."""
from collections import deque
from contextlib import contextmanager
import os
from pathlib import Path
import re
import sys
from threading import Condition, get_ident


def _memory_cgroups(proc):
    """Resolve the current membership against the mounted v1/v2 hierarchy."""
    membership = {}
    for line in (proc / "self/cgroup").read_text().splitlines():
        _, controllers, group = line.split(":", 2)
        if not controllers or "memory" in controllers.split(","):
            membership["cgroup" if controllers else "cgroup2"] = Path(group)
    # In a hybrid hierarchy the v1 memory controller owns memory accounting.
    # An unmounted unified hierarchy may still appear as a 0:: membership.
    if "cgroup" in membership:
        membership.pop("cgroup2", None)
    resolved = set()
    for line in (proc / "self/mountinfo").read_text().splitlines():
        fields, fs = line.split(" - ", 1)
        kind, _, options = fs.split()[:3]
        if kind not in membership or (kind == "cgroup" and "memory" not in options.split(",")):
            continue
        root, mount = (Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), value))
                       for value in fields.split()[3:5])
        group = membership[kind]
        if ".." in group.parts:
            raise RuntimeError(f"cannot resolve EXL3 memory cgroup membership {group}")
        # A cgroup namespace can expose its own root as / while mountinfo
        # names the host subtree. An unrelated bind mount may hide our leaf.
        if group.is_relative_to(root):
            leaf = mount / group.relative_to(root)
        else:
            # Namespace paths alone cannot distinguish our mount from another
            # container's bind mount. cgroup.procs identifies the actual leaf.
            leaf = mount / group.relative_to("/")
            try:
                with (leaf / "cgroup.procs").open() as processes:
                    if not any(line.strip() == str(os.getpid()) for line in processes):
                        continue
            except (FileNotFoundError, PermissionError):
                continue
        if leaf.is_dir():
            resolved.add(kind)
            yield kind, mount, leaf
    if membership.keys() - resolved:
        raise RuntimeError("EXL3 memory cgroup membership is inaccessible")


def _host_headroom(proc=Path("/proc")):
    if sys.platform != "linux":
        import psutil
        return int(psutil.virtual_memory().available)
    for line in (proc / "meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            _, value, unit = line.split()
            if unit != "kB":
                raise ValueError("invalid MemAvailable unit")
            available = int(value) * 1024
            break
    else:
        raise ValueError("missing MemAvailable for EXL3 admission")
    for kind, mount, leaf in _memory_cgroups(proc):
        v2 = kind == "cgroup2"
        p = leaf
        while True:
            limit = p / ("memory.max" if v2 else "memory.limit_in_bytes")
            if limit.exists():
                bound = limit.read_text().strip()
                if bound != "max":
                    current = int((p / ("memory.current" if v2 else "memory.usage_in_bytes")).read_text())
                    stats = dict(line.split() for line in (p / "memory.stat").read_text().splitlines())
                    prefix = "" if v2 else "total_"
                    # Only clean inactive file pages are reclaimable here.
                    dirty = ("file_dirty", "file_writeback") if v2 else ("dirty", "writeback")
                    keys = [prefix + key for key in dirty]
                    reclaimable = 0
                    if prefix + "inactive_file" in stats and all(key in stats for key in keys):
                        inactive = int(stats[prefix + "inactive_file"])
                        reclaimable = max(0, inactive - sum(int(stats[key]) for key in keys))
                    available = min(available, int(bound) - current + reclaimable)
            if p == mount:
                break
            p = p.parent
    return max(0, available)


def _validate_size(size):
    if not isinstance(size, int) or isinstance(size, bool):
        raise TypeError("EXL3 host reservation must be an integer byte count")
    if size < 0:
        raise ValueError("negative EXL3 host reservation")


class _HostPool:
    def __init__(self, headroom):
        self.headroom = headroom
        self.condition = Condition()
        self.reserved = 0
        self.owners = set()
        self.waiters = deque()

    def fits(self, size):
        _validate_size(size)
        with self.condition:
            return size == 0 or self.reserved + size <= self.headroom()

    @contextmanager
    def reserve(self, size):
        _validate_size(size)
        if size == 0:
            yield
            return
        owner = get_ident()
        with self.condition:
            if owner in self.owners:
                raise RuntimeError("nested EXL3 host reservation")
            self.waiters.append(owner)
            try:
                while True:
                    if self.waiters[0] == owner:
                        available = self.headroom()
                        # A newly admitted thread need not have faulted its
                        # tensor pages in yet. Hold its entire reservation.
                        if self.reserved + size <= available:
                            self.owners.add(owner)
                            self.reserved += size
                            break
                        if not self.reserved:
                            raise MemoryError(f"EXL3 host scratch requires {size} bytes, {available} available")
                    self.condition.wait()
            finally:
                self.waiters.remove(owner)
                self.condition.notify_all()
        try:
            yield
        finally:
            with self.condition:
                self.reserved -= size
                self.owners.remove(owner)
                self.condition.notify_all()


_POOL = _HostPool(_host_headroom)


def _after_fork():
    global _POOL
    _POOL = _HostPool(_host_headroom)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def exl3_host_fits(bytes_needed):
    """Preflight only. Each executing offloaded projection must acquire its own reservation."""
    return _POOL.fits(bytes_needed)


def exl3_host_reservation(bytes_needed):
    """Hold the named scratch until the projection returns or raises."""
    return _POOL.reserve(bytes_needed)
