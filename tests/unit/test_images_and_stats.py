import numpy as np
import pandas as pd
import pytest
from PIL import Image

from utils import helpers

def test_generar_estadisticas_counts_only():
    df = pd.DataFrame([[1,2,3],[4,5,6]], columns=["100.0","101.0","102.0"])
    stats = helpers.generar_estadisticas(df, ["Conteo de filas", "Conteo de columnas"])
    assert list(stats.columns) == ["Conteo de filas", "Conteo de columnas"]
    assert int(stats["Conteo de filas"][0]) == 2
    assert int(stats["Conteo de columnas"][0]) == 3

def test_validar_csv_success_with_small_threshold(monkeypatch):
    # Caja blanca: reducimos EXPECTED_* para forzar el camino "✅"
    monkeypatch.setattr(helpers, "EXPECTED_MIN", 3)
    monkeypatch.setattr(helpers, "EXPECTED_MAX", 3)
    monkeypatch.setattr(helpers, "values_cm1", [100.0,101.0,102.0])

    df = pd.DataFrame(
        [[1.0,2.0,3.0],[1.1,2.1,3.1]],
        columns=["100.0","101.0","102.0"]
    )
    msg = helpers.validar_csv(df)
    assert "✅" in msg and "Columnas detectadas" in msg

def test_export_rows_to_images_creates_pngs(tmp_path):
    df = pd.DataFrame(
        [[1.0, 2.0, 3.0],
         [1.1, 2.1, 3.1],
         [0.9, 1.9, 2.9]],
        columns=["100.0","101.0","102.0"]
    )
    out_dir = tmp_path / "imgs"
    n = helpers.export_rows_to_images(df, indices=[0,2], out_dir=out_dir, prefix="grupoA")
    assert n == 2
    assert (out_dir / "grupoA_0.png").exists()
    assert (out_dir / "grupoA_2.png").exists()
