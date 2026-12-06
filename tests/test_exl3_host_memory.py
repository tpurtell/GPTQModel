"""CPU-only admission tests. No CUDA, weights, or numerical fixtures."""
import importlib.util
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
            self.assertEqual(host._host_headroom(proc), 9500)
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

    def test_admissible_widths_share_pool_and_small_matrices_skip_sampling(self):
        pool = host._HostPool(lambda: 104)
        with pool.reserve(52), pool.reserve(52):
            self.assertEqual(pool.reserved, 104)
        pool = host._HostPool(lambda: self.fail("small projection measured host"))
        self.assertTrue(pool.fits(0))
        with pool.reserve(0):
            pass


if __name__ == "__main__":
    unittest.main()
