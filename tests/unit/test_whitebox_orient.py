import pandas as pd
import numpy as np

from utils import helpers

def test_orient_columns_branch_sorts_and_drops_meta(monkeypatch):
    # Alineamos la "referencia" a lo que vamos a pasar (evita Ambiguo por ref_matches)
    monkeypatch.setattr(helpers, "values_cm1", [100.0, 101.0, 102.0])

    # Columnas numéricas y monótonas; metadatos que deben eliminarse
    df = pd.DataFrame(
        [
            [1.0, 1.1, 1.2, "M", 30],
            [2.0, 2.1, 2.2, "F", 28],
        ],
        columns=["100.0", "101.0", "102.0", "GENDER", "AGE"],
    )
    df2, msg = helpers._orient_and_clean_dataframe(
        df,
        expected_min=3,
        expected_max=3,
    )
    assert "Columnas detectadas" in msg
    assert "GENDER" not in df2.columns and "AGE" not in df2.columns
    assert list(map(float, df2.columns)) == [100.0, 101.0, 102.0]

def test_orient_rows_branch_transposes_and_sorts():
    # Frecuencias en PRIMERA COLUMNA -> se debe transponer
    data = {
        "freq": [100.0, 101.0, 102.0],
        "S1":   [1.0,   1.1,   0.9  ],
        "S2":   [2.0,   2.1,   1.9  ],
        "AGE":  ["",    "",    ""   ],  # fila meta debe ignorarse si aparece en primera columna (robustez)
    }
    df = pd.DataFrame(data)
    df2, msg = helpers._orient_and_clean_dataframe(
        df,
        expected_min=3,
        expected_max=3,
    )
    assert "se transpuso" in msg
    # Quedó como (muestras x wavenumbers)
    assert df2.shape[1] == 3
    assert list(map(float, df2.columns)) == sorted(map(float, df2.columns))

def test_orient_ambiguous_returns_hint():
    # Ni columnas ni filas válidas (no-monótono)
    df = pd.DataFrame({"A":[1,2,3], "B":[4,5,6]})
    df2, msg = helpers._orient_and_clean_dataframe(df, expected_min=5, expected_max=6)
    assert "Ambiguo" in msg
    # En caso ambiguo, devuelve DF prácticamente sin normalizar
    assert df2.shape == df.shape
