import os, socket, subprocess, time, sys
import requests
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # raíz del proyecto

def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port

def test_app_starts_and_serves_homepage():
    port = _free_port()
    # Ejecuta: python -m shiny run --port <port> main:app
    cmd = [
        sys.executable, "-m", "coverage", "run", "--parallel-mode",
        "-m", "shiny", "run", "--host", "127.0.0.1", "--port", str(port), "main:app"
    ]
    
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    try:
        base = f"http://127.0.0.1:{port}/"
        ok = False
        t0 = time.time()
        while time.time() - t0 < 30:
            try:
                r = requests.get(base, timeout=2)
                if r.status_code == 200:
                    ok = True
                    break
            except Exception:
                time.sleep(0.5)
        if not ok and proc.stdout:
            print(proc.stdout.read())  # ayuda a depurar si falla
        assert ok, "La app no respondió 200 en /"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
