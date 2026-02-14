import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from typing import Tuple, Optional, Sequence, Set
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# =========================
# Parámetros de dominio
# =========================
columns_to_remove: Set[str] = {"GENDER", "AGE", "HEMOGLOBIN", "GLUCOSE"}
# Primeros bins de referencia (tolerancia)
values_cm1: Sequence[float] = [399.1927, 400.1569, 401.1211, 402.0854, 403.0496, 404.0138, 404.9781, 405.9423, 406.9065]
expected_num_freqs: int = 3736
EXPECTED_MIN = 3736
EXPECTED_MAX = 3740
EPS = 1e-3  # tolerancia comparación floats

# =========================
# Utilidades internas
# =========================
def _to_float_safe(x) -> Optional[float]:
    try:
        if isinstance(x, str):
            x = x.strip()
            if x == "":
                return None
        return float(x)
    except Exception:
        return None

def _is_monotonic_increasing(values: Sequence[float]) -> bool:
    return all(values[i] < values[i+1] for i in range(len(values)-1))

def _score_match_with_ref(seq: Sequence[float], ref: Sequence[float], eps: float = EPS) -> int:
    """Cuenta cuántos de los primeros len(ref) elementos de 'seq' ≈ ref[i]."""
    if not seq or not ref:
        return 0
    m = 0
    for i in range(min(len(seq), len(ref))):
        if seq[i] is not None and abs(seq[i] - ref[i]) <= eps:
            m += 1
    return m

def _extract_numeric_headers_from_columns(df: pd.DataFrame, drop_cols: Set[str]) -> Tuple[Sequence[float], pd.DataFrame]:
    """Asume frecuencias en nombres de columna; elimina metadatos si están como columnas."""
    cols = [c for c in df.columns if c not in drop_cols]
    nums = [_to_float_safe(c) for c in cols]
    df2 = df.drop(columns=[c for c in df.columns if c in drop_cols], errors="ignore")
    if any(v is None for v in nums):
        return [], df2
    return nums, df2

def _extract_numeric_headers_from_first_column(df: pd.DataFrame, meta_rows: Set[str]) -> Tuple[Sequence[float], pd.DataFrame]:
    """Asume frecuencias en la primera columna; filtra filas de metadatos y devuelve esa columna como secuencia."""
    if df.shape[1] == 0:
        return [], df
    first_col = df.columns[0]
    mask_meta_row = df[first_col].astype(str).isin(meta_rows)
    df2 = df.loc[~mask_meta_row].copy()
    freqs = [_to_float_safe(v) for v in df2[first_col].tolist()]
    if any(v is None for v in freqs):
        return [], df2
    return freqs, df2 


def _score_candidate(freqs: Sequence[float], expected_min: int, expected_max: int, ref: Sequence[float]) -> dict:
    if not freqs:
        return {"ok": False, "len_ok": False, "mono": False, "ref_matches": 0}
    length_ok = (expected_min <= len(freqs) <= expected_max)
    mono = _is_monotonic_increasing(freqs)
    ref_matches = _score_match_with_ref(freqs, ref, EPS)
    ok = length_ok and mono
    return {"ok": ok, "len_ok": length_ok, "mono": mono, "ref_matches": ref_matches}

# =========================
# Orientación + limpieza
# =========================
def _orient_and_clean_dataframe(
    df: pd.DataFrame,
    meta_cols: Set[str] = None,
    freq_ref_start: Sequence[float] = None,
    expected_min: int = None,
    expected_max: int = None
) -> Tuple[pd.DataFrame, str]:
    """
    Devuelve (df_orientado, mensaje). Estándar de salida:
      - filas = muestras
      - columnas = características (frecuencias numéricas ordenadas crecientemente)
    """
    # Asignar valores por defecto si no se pasan
    # ESTO PERMITE QUE LAS PRUEBAS FUNCIONEN
    if meta_cols is None:
        meta_cols = columns_to_remove
    if freq_ref_start is None:
        freq_ref_start = values_cm1
    if expected_min is None:
        expected_min = EXPECTED_MIN
    if expected_max is None:
        expected_max = EXPECTED_MAX
    if df is None or df.empty:
        return df, "❌ DataFrame vacío o no cargado."

    # Quitar filas/columnas totalmente vacías
    df = df.dropna(axis=0, how='all').dropna(axis=1, how='all')

    # Candidato A: frecuencias en columnas
    cols_freqs, df_cols = _extract_numeric_headers_from_columns(df, meta_cols)
    score_cols = _score_candidate(cols_freqs, expected_min, expected_max, freq_ref_start)

    # Candidato B: frecuencias en primera columna (→ transponer)
    rows_freqs, df_rows = _extract_numeric_headers_from_first_column(df, meta_cols)
    score_rows = _score_candidate(rows_freqs, expected_min, expected_max, freq_ref_start)

    def key_fn(s):
        # prioridad: ok -> ref_matches -> len_ok
        return (int(s["ok"]), s["ref_matches"], int(s["len_ok"]))

    pick_columns = key_fn(score_cols) >= key_fn(score_rows)

    if pick_columns and score_cols["ok"]:
        df_final = df_cols.copy()
        # Ordenar columnas por frecuencia y descartar no numéricas
        freq_map = {c: _to_float_safe(c) for c in df_final.columns}
        bad_cols = [c for c, v in freq_map.items() if v is None]
        if bad_cols:
            df_final = df_final.drop(columns=bad_cols, errors="ignore")
            freq_map = {c: _to_float_safe(c) for c in df_final.columns}
        ordered_cols = sorted(df_final.columns, key=lambda c: freq_map[c])
        df_final = df_final[ordered_cols]
        msg = f"👍 Columnas detectadas como características. (len={len(ordered_cols)}, ref_matches={score_cols['ref_matches']})"
        return df_final, msg

    if (not pick_columns) and score_rows["ok"]:
        df_final = df_rows.copy()
        first_col = df_final.columns[0]
        # Usar la primera columna como índice (frecuencias), luego transponer
        df_final.index = pd.to_numeric(df_final[first_col], errors="coerce")
        df_final = df_final.drop(columns=[first_col])
        df_final = df_final.T
        # Ordenar columnas por frecuencia
        ordered_cols = sorted(df_final.columns)
        df_final = df_final[ordered_cols]
        # Quitar metadatos si quedaran como columnas (poco probable)
        df_final = df_final.drop(columns=[c for c in df_final.columns if str(c) in meta_cols], errors="ignore")
        msg = f"👍 Frecuencias en primera columna; se transpuso. (len={len(ordered_cols)}, ref_matches={score_rows['ref_matches']})"
        return df_final, msg

    hint = f"⚠️ Ambiguo. Columnas={score_cols} | Filas={score_rows}"
    return df, hint

# === API PÚBLICA (compatible con tu server) ===

def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    ***COMPATIBLE CON TU APP***
    - Devuelve un DataFrame listo para graficar:
        filas = muestras
        columnas = frecuencias numéricas (ordenadas)
    - Además elimina columnas de metadatos si estuvieran presentes.
    """
    if df is None:
        return None
    df2, _ = _orient_and_clean_dataframe(df)
    return df2

def validar_csv(df: pd.DataFrame) -> str:
    """
    ***COMPATIBLE CON TU APP***
    - Devuelve SOLO un texto con el resultado de validación.
    - Internamente orienta + limpia igual que clean_dataframe, pero aquí no expone el df.
    """
    if df is None or df.empty:
        return "❌ No se ha cargado ningún archivo o está vacío."
    df2, info = _orient_and_clean_dataframe(df)

    n_cols = df2.shape[1]
    if not (EXPECTED_MIN <= n_cols <= EXPECTED_MAX):
        return f"❌ Se esperaban {EXPECTED_MIN}–{EXPECTED_MAX} columnas de frecuencias; encontradas: {n_cols}. | {info}"

    if not all(pd.api.types.is_numeric_dtype(df2[c]) for c in df2.columns):
        return f"❌ Todas las columnas (frecuencias) deben ser numéricas. | {info}"

    # Nota opcional: coincidencias con referencia
    ordered_vals = list(df2.columns[:len(values_cm1)])
    ordered_vals_float = [_to_float_safe(v) for v in ordered_vals]
    ref_matches = _score_match_with_ref(ordered_vals_float, values_cm1, EPS)

    return f"✅ El archivo cumple con las validaciones. {info} | ref_matches={ref_matches}/{len(values_cm1)}"

def generar_estadisticas(df: pd.DataFrame, options):
    if df is None or df.empty:
        return pd.DataFrame()
    stats = {}
    if "Conteo de filas" in options:
        stats["Conteo de filas"] = [df.shape[0]]
    if "Conteo de columnas" in options:
        stats["Conteo de columnas"] = [df.shape[1]]
    return pd.DataFrame(stats)

# (Opcional para otros flujos) devuelve también el df
def validar_csv_plus(df: pd.DataFrame) -> Tuple[str, pd.DataFrame]:
    if df is None or df.empty:
        return "❌ No se ha cargado ningún archivo o está vacío.", df
    df2, info = _orient_and_clean_dataframe(df)
    n_cols = df2.shape[1]
    if not (EXPECTED_MIN <= n_cols <= EXPECTED_MAX):
        return f"❌ Se esperaban {EXPECTED_MIN}–{EXPECTED_MAX} columnas; encontradas: {n_cols}. | {info}", df2
    if not all(pd.api.types.is_numeric_dtype(df2[c]) for c in df2.columns):
        return f"❌ Todas las columnas deben ser numéricas. | {info}", df2
    return f"✅ OK. {info}", df2


def preparar_imagen_para_prediccion(ruta_imagen, img_size):
    """
    Carga una imagen, la procesa igual que el dataset original y la deja lista para predicción.
    """
    img = load_img(ruta_imagen, color_mode='grayscale', target_size=img_size)
    img_array = img_to_array(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # (1, alto, ancho, 1)
    return img_array

# helpers.py (Función Corregida y Adaptada)

# ... (todas las funciones helper y definiciones de parámetros deben permanecer intactas)

def _sanitize_prefix(prefix: str) -> str:
    p = (prefix or "muestra").strip()
    if not p:
        p = "muestra"
    # Reemplaza caracteres no [a-zA-Z0-9_-] por "_"
    p = "".join(c if (c.isalnum() or c in "-_") else "_" for c in p)
    return p

def export_rows_to_images(
    df: pd.DataFrame,
    indices,
    out_dir,
    prefix: str = "muestra",
    dpi: int = 100,
    region: tuple | None = None,
):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if df is None or df.empty:
        return 0

    # Misma lógica de orientación que en la pestaña de análisis
    df = clean_dataframe(df)

    # Frecuencias en las columnas
    columnas = pd.Series(df.columns).astype(float)

    # --- Definir rango de trabajo ---
    # Si no se pasa región -> espectro completo 400–4000 cm-1
    if region is None:
        min_cm, max_cm = 400.0, 4000.0
    else:
        min_cm, max_cm = region

    mask = (columnas >= min_cm) & (columnas <= max_cm)
    if not mask.any():
        # Si no hay columnas en ese rango, usamos todas
        mask = np.ones_like(columnas.values, dtype=bool)

    x_vals = columnas.values[mask]

    prefix = _sanitize_prefix(prefix)
    count = 0

    # Tamaño de la figura: se mantiene como hasta ahora
    FIG_WIDTH = 11
    FIG_HEIGHT = 4

    for idx in indices:
        if idx < 0 or idx >= len(df):
            continue

        # Absorbancias de la muestra en el rango elegido
        y_vals_all = df.iloc[idx].astype(float).values
        y_vals = y_vals_all[mask]

        # === MISMO ESTILO QUE ImgConvertidor ===
        plt.figure(figsize=(FIG_WIDTH, FIG_HEIGHT), dpi=dpi)
        plt.plot(x_vals, y_vals, color="black", linewidth=0.6)
        plt.axis("off")  # sin ejes

        fname = out / f"{prefix}_{idx}.png"
        plt.savefig(fname, bbox_inches="tight", pad_inches=0)
        plt.close()

        count += 1

    return count