# tests/test_integration.py
import os, sys, subprocess, time
from urllib.request import urlopen
from urllib.error import URLError

def test_app_starts_and_serves_homepage():
    # Raíz del proyecto (padre de tests/)
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
    # Lanza la app en un puerto libre
    proc = subprocess.Popen(
        [sys.executable, "-m", "shiny", "run", "--port", "8765", "main.py"],
        cwd=root,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    try:
        ok = False
        for _ in range(60):  # ~30s
            try:
                with urlopen("http://127.0.0.1:8000/") as resp:
                    if resp.status == 200:
                        ok = True
                        break
            except URLError:
                time.sleep(0.5)
        assert ok, "La app no respondió 200 en /"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()