import os
import sys
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from shiny.pytest import create_app_fixture

# agrega la RAÍZ del proyecto al path (padre de tests/)
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# backend headless para imágenes (matplotlib)
os.environ.setdefault("MPLBACKEND", "Agg")

@pytest.fixture
def small_good_df():
    cols = ["100.0", "101.0", "102.0"]
    data = np.array([
        [1.0, 2.0, 3.0],
        [1.1, 2.1, 3.1],
        [0.9, 1.9, 2.9],
        [1.5, 2.5, 3.5],
    ])
    return pd.DataFrame(data, columns=cols)

@pytest.fixture
def df_with_meta_columns():
    cols = ["GENDER","AGE","HEMOGLOBIN","GLUCOSE","100.0","101.0","102.0"]
    data = np.array([
        [0,25,13.2,90, 1.0,2.0,3.0],
        [1,30,14.1,95, 1.1,2.1,3.1],
    ])
    return pd.DataFrame(data, columns=cols)

@pytest.fixture
def good_csv(tmp_path: Path) -> Path:
    """Un CSV de prueba válido con 3 columnas."""
    df = pd.DataFrame({
        "100.0": [1.0, 1.1, 0.9],
        "101.0": [2.0, 2.1, 1.9],
        "102.0": [3.0, 3.1, 2.9],
    })
    p = tmp_path / "good.csv"
    df.to_csv(p, index=False)
    return p

def pytest_sessionfinish(session, exitstatus):
    try:
        import coverage
        cov = coverage.Coverage()
        cov.combine()
        cov.save()
    except Exception:
        pass

# Lanza tu app de Shiny en tests E2E
APP_PATH = ROOT / "main.py"        # …/MyAppShiny/main.py
app = create_app_fixture(str(APP_PATH))