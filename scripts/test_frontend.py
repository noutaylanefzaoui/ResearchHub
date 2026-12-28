"""Run Playwright against a real local backend using a temporary SQLite DB."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import shutil
import socket
import subprocess
import sys
import time
import httpx

ROOT = Path(__file__).resolve().parents[1]



def main():
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    if not npm:
        raise SystemExit("Node.js and npm must be installed")
    # Use a free loopback port so tests cannot accidentally reach a regular user database.
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    target = f"http://127.0.0.1:{port}"
    with TemporaryDirectory() as folder:
        env = {**os.environ, "RESEARCHHUB_DB": str(Path(folder) / "e2e.sqlite3"),
               "RESEARCHHUB_API_TARGET": target, "RESEARCHHUB_E2E_ISOLATED": "1", "OMP_NUM_THREADS": "1",
               "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        log = Path(folder) / "backend.log"
        with log.open("w", encoding="utf-8") as handle:
            backend = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "backend.app.main:app",
                 "--host", "127.0.0.1", "--port", str(port)],
                cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
            try:
                with httpx.Client(trust_env=False, timeout=2) as client:
                    for _ in range(60):
                        if backend.poll() is not None:
                            raise RuntimeError("Temporary backend exited")
                        try:
                            if client.get(target + "/ready").status_code == 200:
                                break
                        except httpx.HTTPError:
                            pass
                        time.sleep(1)
                    else:
                        raise RuntimeError("Backend not ready; generate data and M3 artifacts")
                if backend.poll() is not None:
                    raise RuntimeError("Temporary backend exited")
                subprocess.run([npm, "run", "test:e2e"], cwd=ROOT / "frontend", env=env, check=True)
            finally:
                backend.terminate()
                try:
                    backend.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    backend.kill()
                    backend.wait()
                if sys.exc_info()[0]:
                    print(log.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
