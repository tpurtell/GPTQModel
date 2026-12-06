"""CPU-only admission tests. No CUDA, weights, or numerical fixtures."""
import importlib.util
import os
from pathlib import Path
import threading
import unittest
from tempfile import TemporaryDirectory

SRC = Path(__file__).resolve().parents[1] / "gptqmodel/exllamav3/modules/quant/exl3_lib/host_memory.py"
spec = importlib.util.spec_from_file_location("host_memory", SRC)
host = importlib.util.module_from_spec(spec)
spec.loader.exec_module(host)


class HostAdmissionTest(unittest.TestCase):
    def test_parent_cgroup_caps_headroom_with_only_clean_inactive_file(self):
        with TemporaryDirectory() as directory:
            proc = Path(directory)
            mount = proc / "mount point"
            parent = mount / "jobs"
            leaf = parent / "widths"
            leaf.mkdir(parents=True)
            (proc / "self").mkdir()
            (proc / "meminfo").write_text("MemAvailable: 100 kB\n")
            (proc / "self/cgroup").write_text("0::/tenant/jobs/widths\n")
            escaped = str(mount).replace(" ", r"\040")
            (proc / "self/mountinfo").write_text(f"1 2 0:1 /tenant {escaped} rw - cgroup2 cgroup rw\n")
            (leaf / "memory.max").write_text("max")
            (parent / "memory.max").write_text("80000")
            (parent / "memory.current").write_text("75000")
            (parent / "memory.stat").write_text("inactive_file 10000\nfile_dirty 3000\nfile_writeback 2000\nshmem 500\n")
            self.assertEqual(host._host_headroom(proc), 10000)
            (parent / "memory.stat").write_text("file_dirty 3000\nfile_writeback 2000\nshmem 500\n")
            self.assertEqual(host._host_headroom(proc), 5000)
            (parent / "memory.stat").write_text("inactive_file 10000\nfile_dirty 3000\nfile_writeback 2000\n")
            (proc / "meminfo").write_text("MemAvailable: 8 kB\n")
            self.assertEqual(host._host_headroom(proc), 8192)
            (proc / "self/cgroup").write_text("0::/tenant/nonexistent\n")
            with self.assertRaisesRegex(RuntimeError, "inaccessible"):
                host._host_headroom(proc)

    def test_insufficient_single_width_fails_before_body_and_exception_releases(self):
        pool = host._HostPool(lambda: 60)
        with self.assertRaisesRegex(MemoryError, "61 bytes, 60 available"), pool.reserve(61):
            self.fail("entered")
        with self.assertRaisesRegex(ValueError, "body"), pool.reserve(60):
            self.assertFalse(pool.fits(1))
            raise ValueError("body")
        self.assertTrue(pool.fits(60))
        with pool.reserve(60):
            self.assertEqual(pool.reserved, 60)

    def test_competing_width_waits_for_retirement_and_rechecks_retained_bytes(self):
        checked = threading.Event()
        def headroom():
            if threading.current_thread() is worker:
                checked.set()
            return available[0]

        available = [80]
        pool = host._HostPool(headroom)
        entered = []
        def width():
            with pool.reserve(52):
                entered.append(pool.reserved)
        worker = threading.Thread(target=width)
        with pool.reserve(52):
            worker.start()
            self.assertTrue(checked.wait(2))
            self.assertEqual(entered, [])
            available[0] -= 2  # completed packed K8 remains resident
        worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertEqual(entered, [52])
        self.assertEqual(pool.reserved, 0)

    def test_pure_v1_memory_controller_owns_hybrid_membership(self):
        with TemporaryDirectory() as directory:
            proc = Path(directory)
            mount = proc / "memory"
            leaf = mount / "job"
            leaf.mkdir(parents=True)
            (proc / "self").mkdir()
            (proc / "meminfo").write_text("MemAvailable: 100 kB\n")
            (proc / "self/cgroup").write_text("0::/\n5:memory:/job\n")
            (proc / "self/mountinfo").write_text(f"1 2 0:1 / {mount} rw - cgroup memory rw,memory\n")
            (mount / "memory.limit_in_bytes").write_text("20000")
            (mount / "memory.usage_in_bytes").write_text("15000")
            (mount / "memory.stat").write_text("total_inactive_file 2000\ntotal_dirty 200\ntotal_writeback 300\n")
            self.assertEqual(host._host_headroom(proc), 6500)

    def test_private_namespace_ignores_unrelated_subtree_binds(self):
        with TemporaryDirectory() as directory:
            proc = Path(directory)
            (proc / "self").mkdir()
            (proc / "self/cgroup").write_text("0::/\n")
            (proc / "meminfo").write_text("MemAvailable: 100 kB\n")
            mounts = []
            for name, pid, bound in (("other", 0, 1), ("ours", os.getpid(), 22000)):
                mount = proc / name
                mount.mkdir()
                (mount / "cgroup.procs").write_text(f"{pid}\n")
                (mount / "memory.max").write_text(str(bound))
                (mount / "memory.current").write_text("0")
                (mount / "memory.stat").write_text("")
                mounts.append(f"1 2 0:1 /containers/{name} {mount} rw - cgroup2 cgroup rw\n")
            (proc / "self/mountinfo").write_text("".join(mounts))
            self.assertEqual(host._host_headroom(proc), 22000)
            (proc / "self/mountinfo").write_text(mounts[0])
            with self.assertRaisesRegex(RuntimeError, "inaccessible"):
                host._host_headroom(proc)

    def test_nested_positive_reservation_fails_even_if_it_would_fit(self):
        pool = host._HostPool(lambda: 104)
        with pool.reserve(52):
            for size in (52, 53):
                with self.assertRaisesRegex(RuntimeError, "nested"), pool.reserve(size):
                    self.fail("nested reservation admitted")

    def test_zero_skips_sampling_and_bool_is_not_a_size(self):
        pool = host._HostPool(lambda: self.fail("small projection measured host"))
        self.assertTrue(pool.fits(0))
        with pool.reserve(0):
            pass
        with self.assertRaises(TypeError):
            host.exl3_host_fits(False)
        with self.assertRaises(TypeError), host.exl3_host_reservation(True):
            self.fail("boolean reservation admitted")

    def test_two_threads_share_pool_when_both_fit(self):
        pool = host._HostPool(lambda: 10)
        observed = []
        def width():
            with pool.reserve(6):
                observed.append(pool.reserved)
        with pool.reserve(4):
            worker = threading.Thread(target=width, daemon=True)
            worker.start()
            worker.join(2)
            self.assertFalse(worker.is_alive())
        self.assertEqual(observed, [10])

    def test_waiters_enter_fifo_even_if_second_request_fits(self):
        pool = host._HostPool(lambda: 10)
        seen = [threading.Event(), threading.Event()]
        sizes = (10, 1)
        entered = []
        threads = []
        original_wait = pool.condition.wait

        def observed_wait():
            seen[threads.index(threading.current_thread())].set()
            return original_wait(timeout=5)
        pool.condition.wait = observed_wait

        def width(index):
            with pool.reserve(sizes[index]):
                entered.append(index)

        with pool.reserve(8):
            for index in range(2):
                thread = threading.Thread(target=width, args=(index,), daemon=True)
                threads.append(thread)
                thread.start()
                self.assertTrue(seen[index].wait(2))
            self.assertEqual(entered, [])
        for thread in threads:
            thread.join(2)
            self.assertFalse(thread.is_alive())
        self.assertEqual(entered, [0, 1])

    @unittest.skipUnless(hasattr(os, "fork"), "requires fork")
    def test_after_fork_child_starts_with_a_fresh_pool(self):
        old_pool = host._POOL
        try:
            host._POOL = host._HostPool(lambda: 10)
            with host.exl3_host_reservation(10):
                pid = os.fork()
                if pid == 0:
                    pool = host._POOL
                    os._exit(int(bool(pool.reserved or pool.owners or pool.waiters)))
                _, status = os.waitpid(pid, 0)
                self.assertEqual(os.waitstatus_to_exitcode(status), 0)
                self.assertEqual(host._POOL.reserved, 10)
        finally:
            host._POOL = old_pool


if __name__ == "__main__":
    unittest.main()
