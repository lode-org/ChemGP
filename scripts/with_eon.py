"""Run one client with a local eOn server and return the client's exit code."""

import argparse
import os
import socket
import subprocess
import time


def wait_until_listening(server, address, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"eonclient exited during startup ({server.returncode})")
        try:
            with socket.create_connection(address, timeout=1):
                return
        except OSError:
            time.sleep(0.2)
    raise TimeoutError(f"eonclient did not listen on {address} within {timeout}s")


def run(server_command, client, address, timeout=120):
    # A stale listener would send calculations to the wrong potential.
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(address)
    host, port = address
    env = dict(os.environ, RGPOT_HOST=host, RGPOT_PORT=str(port))
    with subprocess.Popen(server_command) as server:
        try:
            wait_until_listening(server, address, timeout)
            return subprocess.run(client, env=env).returncode
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("potential", choices=("lj", "metatomic"))
    parser.add_argument("client", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.client:
        parser.error("supply the client executable and its arguments")
    address = ("127.0.0.1", 12345)
    server = [
        "eonclient", "-p", args.potential,
        "--serve-host", address[0], "--serve-port", str(address[1]),
    ]
    if args.potential == "metatomic":
        server.extend(["--config", "config/eon_serve_petmad.ini"])
    return run(server, args.client, address)


if __name__ == "__main__":
    raise SystemExit(main())
