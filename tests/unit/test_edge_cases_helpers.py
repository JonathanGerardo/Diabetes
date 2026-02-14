import pandas as pd
import numpy as np
import pytest
from utils import helpers

def test__to_float_safe_handles_empty_str():
    assert helpers._to_float_safe('') is None  # L27

def test__score_match_with_ref_empty_seq():
    assert helpers._score_match_with_ref([], [1.0, 2.0]) == 0  # L38

def test__extract_first_column_zero_cols():
    df = pd.DataFrame()  # 0 columnas
    freqs, df2 = helpers._extract_numeric_headers_from_first_column(df, meta_rows={'AGE','GENDER'})
    assert freqs == [] and df2.equals(df)  # L57

def test__extract_first_column_non_numeric_row():
    df = pd.DataFrame({'freq': ['','101','102'], 'S1':[1,2,3]})
    freqs, df2 = helpers._extract_numeric_headers_from_first_column(df, meta_rows={'AGE','GENDER'})
    assert freqs == [] and 'freq' in df2.columns  # L63

def test__orient_defaults_and_empty_df():
    out, msg = helpers._orient_and_clean_dataframe(pd.DataFrame())
    assert "vacío" in msg.lower()  # L93-100 + L102

def test__orient_drop_bad_cols():
    df = pd.DataFrame([[1,2,3],[4,5,6]], columns=['100.0','junk','101.0'])
    
    # La DataFrame sin 'junk' tendrá 2 columnas ('100.0', '101.0')
    # Debemos decirle a la función que 2 columnas es el número esperado.
    out, _ = helpers._orient_and_clean_dataframe(
        df, 
        meta_cols={'junk'},
        expected_min=2,  # <-- AÑADIR ESTO
        expected_max=2   # <-- AÑADIR ESTO
    )
    
    assert 'junk' not in out.columns
    # Esta segunda comprobación también es buena idea:
    assert list(map(float, out.columns)) == [100.0, 101.0]

def test_clean_dataframe_none_returns_none():
    assert helpers.clean_dataframe(None) is None  # L163

def test_validar_csv_none():
    assert "vacío" in helpers.validar_csv(None)  # L174

def test_validar_csv_non_numeric_after_orient(monkeypatch):
    monkeypatch.setattr(helpers, "EXPECTED_MIN", 2)
    monkeypatch.setattr(helpers, "EXPECTED_MAX", 3)
    monkeypatch.setattr(helpers, "values_cm1", [100.0, 101.0])
    df = pd.DataFrame([[1,'x'],[2,3]], columns=['100.0','101.0'])
    msg = helpers.validar_csv(df)
    assert "deben ser numéricas" in msg  # L182

def test_generar_estadisticas_none():
    assert helpers.generar_estadisticas(None, ["Conteo de filas"]).empty  # L193

def test_validar_csv_plus_branches(monkeypatch):
    monkeypatch.setattr(helpers, "EXPECTED_MIN", 3)
    monkeypatch.setattr(helpers, "EXPECTED_MAX", 3)
    # none
    msg, df = helpers.validar_csv_plus(None)
    assert "vacío" in msg.lower()  # L203-204
    # wrong num cols
    df_wrong = pd.DataFrame([[1,2]], columns=['100.0','101.0'])
    msg, _ = helpers.validar_csv_plus(df_wrong)
    assert "Se esperaban" in msg  # L207
    # non numeric
    df_nn = pd.DataFrame([[1,'x','3']], columns=['100.0','101.0','102.0'])
    msg, _ = helpers.validar_csv_plus(df_nn)
    assert "deben ser numéricas" in msg  # L209
    # ok
    df_ok = pd.DataFrame([[1,2,3]], columns=['100.0','101.0','102.0'])
    msg, df3 = helpers.validar_csv_plus(df_ok)
    assert "✅" in msg and df3.shape == (1,3)  # L211

def test__sanitize_prefix_blank_and_invalids():
    assert helpers._sanitize_prefix("   ") == "muestra"  # L227
    assert helpers._sanitize_prefix("a b/c*d") == "a_b_c_d"

def test_export_rows_to_images_skips_oob(tmp_path):
    df = pd.DataFrame([[1,2,3],[4,5,6]], columns=['100.0','101.0','102.0'])
    n = helpers.export_rows_to_images(df, indices=[-1,99,1], out_dir=tmp_path, prefix="pfx")
    assert n == 1  # L242
