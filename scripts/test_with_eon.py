"""Check listener readiness, client failures and cleanup without a potential."""

import socket
import sys
import unittest

from with_eon import run


def spare_address():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()


class ServerLifetime(unittest.TestCase):
    def assert_stopped(self, address):
        with socket.socket() as probe:
            self.assertNotEqual(probe.connect_ex(address), 0)

    def test_client_sees_the_endpoint_and_returns_its_status(self):
        address = spare_address()
        server = [sys.executable, "-m", "http.server", str(address[1]), "--bind", address[0]]
        client = """
import os
import socket

with socket.create_connection((os.environ["RGPOT_HOST"], int(os.environ["RGPOT_PORT"]))):
    raise SystemExit(23)
"""
        self.assertEqual(run(server, [sys.executable, "-c", client], address), 23)
        self.assert_stopped(address)

    def test_startup_failure(self):
        address = spare_address()
        with self.assertRaisesRegex(RuntimeError, "startup .*17"):
            run([sys.executable, "-c", "raise SystemExit(17)"], ["unused"], address)
        self.assert_stopped(address)

    def test_timeout(self):
        address = spare_address()
        with self.assertRaises(TimeoutError):
            run([sys.executable, "-c", "import time; time.sleep(60)"], ["unused"], address, 0.1)
        self.assert_stopped(address)

    def test_existing_listener(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            with self.assertRaisesRegex(OSError, "Address already in use"):
                run(["unused"], ["unused"], listener.getsockname())


if __name__ == "__main__":
    unittest.main()
