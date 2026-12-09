from pathlib import Path
import socket
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from worldaakit._engine.runtime import ManagedProcess, RuntimeExecutor, _owned_listener
from worldaakit.contracts import RuntimeSpec


class ServiceReadinessTests(unittest.TestCase):
    @unittest.skipUnless(Path('/proc/self/net/tcp').is_file(), 'Linux procfs readiness')
    def test_live_readiness_does_not_send_a_fake_application_request(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            port_file, accepted = root/'port', root/'accepted'
            command = [sys.executable, '-c',
                       'import socket;from pathlib import Path;'
                       "s=socket.socket();s.bind(('127.0.0.1',0));s.listen();"
                       f'Path({str(port_file)!r}).write_text(str(s.getsockname()[1]));'
                       f'c,_=s.accept();Path({str(accepted)!r}).touch();c.close();s.close()']
            with RuntimeExecutor(RuntimeSpec()).start(command, cwd=root, log_dir=root, name='ready') as service:
                deadline = time.monotonic()+5
                while not port_file.exists() and time.monotonic()<deadline:
                    time.sleep(.01)
                port = int(port_file.read_text())
                service.wait_for_port('127.0.0.1', port, 2, verify_owner=True)
                self.assertFalse(accepted.exists())
                with socket.create_connection(('127.0.0.1', port), timeout=1):
                    pass
                service.process.wait(timeout=2)
                self.assertTrue(accepted.exists())

    def test_default_readiness_preserves_tcp_probe_for_other_callers(self):
        process = Mock(pid=123)
        process.poll.return_value = None
        service = ManagedProcess(process, (), Path("stdout"), Path("stderr"), 0)
        with patch("worldaakit._engine.runtime._owned_listener", side_effect=AssertionError("must opt in")), \
             patch("worldaakit._engine.runtime.socket.create_connection") as connect:
            service.wait_for_port("service.example", 8080, 1)
            connect.assert_called_once_with(("service.example", 8080), timeout=1)

    def table(self, root, inode='42'):
        path = root/'100/net/tcp'
        path.parent.mkdir(parents=True)
        path.write_text('header\n0: 0100007F:1F90 00000000:0000 0A 0:0 0:0 0 0 0 '+inode+'\n')
        return path

    def test_unrelated_listener_does_not_make_owned_policy_ready(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.table(root)
            (root/'100/fd').mkdir()
            (root/'100/fd/3').symlink_to('socket:[99]')
            self.assertFalse(_owned_listener(100, '127.0.0.1', 8080, root))
            (root/'100/fd/4').symlink_to('socket:[42]')
            self.assertTrue(_owned_listener(100, '127.0.0.1', 8080, root))

    def test_server_owned_by_a_child_is_supported(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.table(root)
            (root/'100/fd').mkdir()
            children = root/'100/task/100/children'
            children.parent.mkdir(parents=True)
            children.write_text('101')
            (root/'101/fd').mkdir(parents=True)
            (root/'101/fd/4').symlink_to('socket:[42]')
            self.assertTrue(_owned_listener(100, '127.0.0.1', 8080, root))

    def test_bound_interface_and_procfs_availability(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.assertIsNone(_owned_listener(100, '127.0.0.1', 8080, root))
            path = self.table(root)
            path.write_text(path.read_text().replace('0100007F', '0200007F'))
            (root/'100/fd').mkdir()
            (root/'100/fd/4').symlink_to('socket:[42]')
            self.assertFalse(_owned_listener(100, '127.0.0.1', 8080, root))


if __name__ == '__main__':
    unittest.main()
