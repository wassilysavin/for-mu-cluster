"""Linux regressions for a backend bound to its creating thread's lifetime."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]
CHILD = """
import ctypes, os, signal, sys
libc = ctypes.CDLL(None, use_errno=True)
if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
    raise OSError(ctypes.get_errno(), "prctl failed")
if os.getppid() != int(sys.argv[1]):
    raise RuntimeError("parent exited before startup")
print("READY " + str(os.getpid()), flush=True)
while True:
    signal.pause()
"""


@unittest.skipUnless(sys.platform == "linux", "Real Linux PR_SET_PDEATHSIG behavior")
class BackendLifetimeTests(unittest.TestCase):
    def setUp(self):
        directory = ROOT / ".runtime" / "tmp"
        directory.mkdir(parents=True, exist_ok=True)
        temporary = TemporaryDirectory(dir=directory)
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def ready(self, process):
        self.assertTrue(select.select([process.stdout], [], [], 5)[0], "Child did not report readiness")
        line = process.stdout.readline()
        self.assertRegex(line, r"^READY [0-9]+\n$")
        return int(line.split()[1])

    def cleanup(self, process):
        if process.poll() is None:
            process.kill()
        process.wait(timeout=5)
        if process.stdin:
            process.stdin.close()
        if process.stdout:
            process.stdout.close()

    def launch(self):
        process = subprocess.Popen([sys.executable, "-B", "-c", CHILD, str(os.getpid())],
                                   cwd=self.directory, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)
        self.addCleanup(self.cleanup, process)
        self.assertEqual(self.ready(process), process.pid)
        return process

    def test_worker_created_backend_dies_when_pool_retires_its_creator_thread(self):
        with ThreadPoolExecutor(max_workers=1) as pool:
            process = pool.submit(self.launch).result(timeout=10)
            self.assertIsNone(process.poll())
        self.assertEqual(process.wait(timeout=5), -signal.SIGKILL)

    def test_main_created_backend_survives_worker_pool_shutdown(self):
        process = self.launch()
        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(list(pool.map(lambda number: number * 2, range(16))), list(range(0, 32, 2)))
        self.assertIsNone(process.poll())

    def test_main_created_backend_still_dies_when_its_parent_process_exits(self):
        supervisor = ("import os,subprocess,sys; "
                      f"child=subprocess.Popen([sys.executable,'-B','-c',{CHILD!r},str(os.getpid())]); "
                      "sys.stdin.buffer.read(1); os._exit(7)")
        process = subprocess.Popen([sys.executable, "-B", "-c", supervisor], cwd=self.directory,
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)
        self.addCleanup(self.cleanup, process)
        child_pid = self.ready(process)
        descriptor = os.pidfd_open(child_pid)
        self.addCleanup(os.close, descriptor)
        def cleanup_child():
            try:
                signal.pidfd_send_signal(descriptor, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self.addCleanup(cleanup_child)
        process.stdin.write("q")
        process.stdin.flush()
        self.assertEqual(process.wait(timeout=5), 7)
        self.assertTrue(select.select([process.stdout], [], [], 5)[0], "Orphan backend still holds stdout open")
        self.assertEqual(process.stdout.read(1), "", "Backend survived the death of its creating process")


if __name__ == "__main__":
    unittest.main()
