import pytest
from server.logic import _generar_texto_recomendacion

def test_recomendaciones_vacias():
    assert _generar_texto_recomendacion(None) == ""

def test_recomendaciones_baja_prob():
    texto = _generar_texto_recomendacion(15.0) # 15%
    assert "muy baja probabilidad" in texto
    assert "Atención" in texto # Asegura que el aviso siempre esté

def test_recomendaciones_moderada_prob():
    texto = _generar_texto_recomendacion(55.0) # 55%
    assert "rango moderado" in texto

def test_recomendaciones_muy_alta_prob():
    texto = _generar_texto_recomendacion(90.0) # 90%
    assert "probabilidad muy elevada" in texto