# tests/unit/test_helpers.py
import pytest
pytest.importorskip("PIL")  # si PIL no carga, marca estos tests como "skipped"
from PIL import Image
import pandas as pd
import numpy as np
from PIL import Image

# Importamos las funciones de tu aplicación
# Esta ruta asume que ejecutas pytest desde la raíz 'MYAPPSHINY'
# Tu archivo test_imports.py ya maneja esto bien.
try:
    from utils import helpers
except ModuleNotFoundError:
    import sys
    sys.path.append('.') # Añade la raíz al path
    from utils import helpers


# --- Pruebas para validar_csv y clean_dataframe ---
# Estas son las funciones MÁS críticas de tu app.

def test_validar_csv_happy_path_cols(small_good_df):
    """
    Prueba que tu fixture 'small_good_df' (que ya tienes en conftest.py)
    pase la validación. Asume que las frecuencias están en las COLUMNAS.
    """
    # Sobrescribimos los valores de referencia para que coincidan con el fixture
    helpers.EXPECTED_MIN = 3
    helpers.EXPECTED_MAX = 3
    helpers.values_cm1 = [100.0, 101.0, 102.0]
    
    df = small_good_df
    mensaje = helpers.validar_csv(df)
    
    assert "✅" in mensaje
    assert "Columnas detectadas" in mensaje

def test_validar_csv_happy_path_rows():
    """
    Prueba que un DataFrame con frecuencias en FILAS (transpuesto)
    también pase la validación y sea transpuesto correctamente.
    """
    helpers.EXPECTED_MIN = 3
    helpers.EXPECTED_MAX = 3
    helpers.values_cm1 = [100.0, 101.0, 102.0]
    
    # Creamos un DF con frecuencias en la primera columna
    data = {
        "Frecuencia": [100.0, 101.0, 102.0],
        "Muestra1": [1.0, 1.1, 0.9],
        "Muestra2": [2.0, 2.1, 1.9],
    }
    df = pd.DataFrame(data)
    
    mensaje = helpers.validar_csv(df)
    
    assert "✅" in mensaje
    assert "se transpuso" in mensaje

def test_validar_csv_bad_shape(small_good_df):
    """
    Prueba que un DF con un número incorrecto de columnas falle.
    """
    helpers.EXPECTED_MIN = 3736 # Restauramos valores reales
    helpers.EXPECTED_MAX = 3740
    
    df = small_good_df # Este DF solo tiene 3 columnas
    mensaje = helpers.validar_csv(df)
    
    assert "❌" in mensaje
    assert "Se esperaban 3736–3740" in mensaje

def test_clean_dataframe_removes_metadata(small_good_df):
    """
    Prueba que clean_dataframe elimine las columnas de metadatos.
    """
    helpers.EXPECTED_MIN = 3 # Ajustamos para el test
    helpers.EXPECTED_MAX = 3
    
    df = small_good_df.copy()
    # Añadimos columnas de metadatos que deben ser eliminadas
    df["GENDER"] = "M"
    df["AGE"] = 50
    
    assert "GENDER" in df.columns
    
    df_limpio = helpers.clean_dataframe(df)
    
    assert "GENDER" not in df_limpio.columns
    assert "AGE" not in df_limpio.columns
    assert len(df_limpio.columns) == 3 # Solo quedan las 3 columnas numéricas

def test_generar_estadisticas(small_good_df):
    """
    Prueba la función de estadísticas.
    NOTA: Tu UI (analysis_tab.py) ofrece "Promedio", "Desviación estándar",
    pero tu función 'generar_estadisticas' en helpers.py solo implementa
    conteos. Esta prueba verifica el comportamiento actual.
    """
    df = small_good_df
    
    # Opciones que SÍ están implementadas
    opciones_ok = ["Conteo de filas", "Conteo de columnas"]
    stats_ok = helpers.generar_estadisticas(df, opciones_ok)
    
    assert "Conteo de filas" in stats_ok.columns
    assert "Conteo de columnas" in stats_ok.columns
    assert stats_ok["Conteo de filas"][0] == 4 # 4 filas en small_good_df
    assert stats_ok["Conteo de columnas"][0] == 3 # 3 cols en small_good_df

    # Opciones que NO están implementadas
    opciones_no = ["Promedio", "Varianza"]
    stats_no = helpers.generar_estadisticas(df, opciones_no)
    
    assert "Promedio" not in stats_no.columns
    assert stats_no.empty

# --- Pruebas para Procesamiento de Imágenes ---
# Usamos el fixture 'tmp_path' de pytest para crear archivos temporales

def test_preparar_imagen_para_prediccion(tmp_path):
    """
    Prueba que la preparación de imagen funcione.
    Crea una imagen falsa, la guarda y la procesa.
    """
    # 1. Crear una imagen falsa
    img_size = (100, 100)
    img_path = tmp_path / "test_image.png"
    img = Image.new('L', img_size, color=255) # 'L' = grayscale
    img.save(img_path)
    
    # 2. Procesar la imagen
    img_array = helpers.preparar_imagen_para_prediccion(str(img_path), img_size)
    
    # 3. Verificar resultados
    # Shape esperado: (1, alto, ancho, 1 canal)
    assert img_array.shape == (1, img_size[0], img_size[1], 1)
    assert img_array.dtype == np.float32
    assert img_array.max() <= 1.0 # Normalizado
    assert img_array.min() >= 0.0

def test_export_rows_to_images(small_good_df, tmp_path):
    """
    Prueba que la exportación a PNG genere archivos.
    """
    df = small_good_df
    out_dir = tmp_path / "export"
    indices = [0, 2] # Exportar filas 0 y 2
    
    count = helpers.export_rows_to_images(df, indices, out_dir, prefix="test")
    
    assert count == 2
    assert (out_dir / "test_0.png").exists()
    assert (out_dir / "test_2.png").exists()
    assert not (out_dir / "test_1.png").exists() # No pedimos la fila 1