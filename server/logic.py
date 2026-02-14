import sys
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from pathlib import Path
from typing import Optional
from shiny import reactive, render, ui
from shinywidgets import render_widget
import os
import numpy as np
try:
    import keras
except Exception:
    keras = None
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
sys.path.append(str(PROJECT_ROOT))
CSV_PATH = BASE_DIR / "Predicciones.csv"

from utils.helpers import clean_dataframe, validar_csv, generar_estadisticas, expected_num_freqs, preparar_imagen_para_prediccion, export_rows_to_images

def load_any_model(path):
    p = str(path)
    if p.endswith(".keras") and keras is not None:
        return keras.models.load_model(p, compile=False, safe_mode=False)
    return tf.keras.models.load_model(p, compile=False)

def _generar_texto_recomendacion(porcentaje: Optional[float]) -> str:
    """Genera el texto de recomendación basado en un % (0-100)."""
    if porcentaje is None:
        return ""

    texto_base = (
        "⚠️ Atención: los resultados del modelo no son 100 % confiables y no sustituyen el juicio médico. "
        "Si su médico ordenó estudios para detectar diabetes, es esencial seguir sus indicaciones independientemente del resultado.\n\n"
    )

    if porcentaje < 20:
        recomendacion = (
            "La predicción sugiere muy baja probabilidad de diabetes, lo cual es alentador, "
            "sin embargo no garantiza ausencia total de riesgo. Se recomienda mantener una dieta balanceada baja en azúcares simples, "
            "incrementar la actividad física moderada de forma regular (por ejemplo caminar al menos 30 minutos diarios), "
            "controlar el peso corporal, dormir bien y realizar chequeos periódicos de glucosa y otros biomarcadores."
        )
    elif porcentaje < 40:
        recomendacion = (
            "Se observa una probabilidad moderadamente baja de diabetes; aunque no hay certeza, conviene adoptar hábitos preventivos: "
            "reducir consumo de alimentos ultraprocesados y bebidas azucaradas, priorizar alimentos integrales ricos en fibra, "
            "realizar ejercicio moderado en la mayoría de días (por ejemplo 150 minutos semanales combinados), manejar el estrés y monitorear valores clínicos con regularidad."
        )
    elif porcentaje < 60:
        recomendacion = (
            "La probabilidad se encuentra en rango moderado, lo que sugiere riesgo perceptible, por lo que resulta prudente actuar preventivamente: "
            "buscar asesoría nutricional para ajustar la dieta, controlar porciones, combinar ejercicio cardiovascular y de fuerza, "
            "evitar sedentarismo prolongado, monitorear periodicidad de glucosa, hemoglobina glicosilada y otros indicadores metabólicos."
        )
    elif porcentaje < 80:
        recomendacion = (
            "Este resultado indica probabilidad alta de diabetes, aunque no es diagnóstico definitivo. Se aconseja intensificar acciones: "
            "diseñar un plan alimenticio personalizado con apoyo profesional, aumentar la frecuencia e intensidad del ejercicio (según tolerancia), "
            "controlar presión arterial, lípidos y otros factores de riesgo, realizar pruebas médicas especializadas frecuentes y atención médica proactiva."
        )
    else:  # 80 % o más
        recomendacion = (
            "La predicción sugiere probabilidad muy elevada de diabetes; sin embargo no reemplaza un diagnóstico confirmado por estudios clínicos. "
            "Mientras tanto, es crítico adoptar medidas urgentes: seguir una dieta enfocada en regulación de glucosa, incrementar actividad física bajo supervisión, "
            "monitoreo constante de niveles de glucosa, acudir a especialistas y evaluar intervenciones preventivas según indicaciones médicas."
        )

    return texto_base + recomendacion


def server(input, output, session):

    @reactive.calc
    def df1_raw():
        file = input.Archivo1()
        return pd.read_csv(file[0]["datapath"]) if file else None

    @reactive.calc
    def df2_raw():
        file = input.Archivo2()
        return pd.read_csv(file[0]["datapath"]) if file else None

    @reactive.calc
    def df1_clean():
        return clean_dataframe(df1_raw())

    @reactive.calc
    def df2_clean():
        return clean_dataframe(df2_raw())

    @render.text
    def validation1():
        return validar_csv(df1_raw())

    @render.text
    def validation2():
        return validar_csv(df2_raw())

    @render.data_frame
    def summary1():
        return generar_estadisticas(df1_clean(), input.stats())

    @render.data_frame
    def summary2():
        return generar_estadisticas(df2_clean(), input.stats())
    
    @reactive.calc
    def df_explore_raw():
        f = input.csv_explore()
        return pd.read_csv(f[0]["datapath"]) if f else None

    @reactive.calc
    def df_explore():
        """
        DataFrame para la pestaña de imágenes:
        - Si el CSV es válido (como en analysis_tab) → devuelve df limpio.
        - Si NO es válido → devuelve None para que no se grafique ni exporte.
        """
        df_raw = df_explore_raw()
        if df_raw is None:
            return None

        # Validar igual que en analysis_tab
        try:
            msg = validar_csv(df_raw)
        except Exception as e:
            # Por seguridad: cualquier error al validar deja el df en None
            print(f"[imagen_tab] Error al validar CSV: {e}", file=sys.stderr)
            return None

        # Si la validación no es exitosa (no empieza con "✅"), no usamos el CSV
        if not msg.startswith("✅"):
            return None

        # Si pasa la validación, ya podemos limpiarlo/orientarlo
        try:
            return clean_dataframe(df_raw)
        except Exception as e:
            print(f"[imagen_tab] Error al limpiar CSV: {e}", file=sys.stderr)
            return None

    @render.text
    def validation_explore():
        """
        Mensaje bajo el input de CSV en imagen_tab.
        Usa las mismas validaciones detalladas que analysis_tab.
        """
        df_raw = df_explore_raw()
        if df_raw is None:
            return "Cargue un CSV con espectros FTIR."

        try:
            # Reutiliza exactamente la misma lógica de validación que en analysis_tab
            return validar_csv(df_raw)
        except Exception as e:
            return f"❌ Error al validar el CSV: {e}"


    @reactive.effect
    def _update_indices_choices():
        d = df_explore()
        if d is None:
            ui.update_selectize("sel_indices", choices=[], selected=[])
            return
        ui.update_selectize("sel_indices", choices=[str(i) for i in range(d.shape[0])])
    
    # Estado para guardar la última predicción sigmoid
    @reactive.calc
    def ultima_prediccion_sigmoid():
        modelo_file = input["Modelo"]()
        imagen_file = input["Imagen"]()

        if modelo_file is None or imagen_file is None:
            return None

        try:
            modelo_path = modelo_file[0]["datapath"]
            model = load_any_model(modelo_path)

            imagen_path = imagen_file[0]["datapath"]
            img_size = model.input_shape[1:3]
            imagen_procesada = preparar_imagen_para_prediccion(imagen_path, img_size)

            pred = model.predict(imagen_procesada)[0][0]
            return pred

        except:
            return None

    
    @render.plot
    def plot_prob_img():
        dfProb = pd.read_csv(CSV_PATH)
        
        indices = range(1, len(dfProb) + 1)

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.scatter(indices, dfProb["Probabilidad_Control"], label="Control", marker='o', color='blue', alpha=0.7)
        ax.scatter(indices, dfProb["Probabilidad_Diabetes"], label="Diabetes", marker='x', color='orange', alpha=0.7)
        ax.axhline(y=0.5, color='red', linestyle='--')

        pred_actual = ultima_prediccion_sigmoid()
        if pred_actual is not None:
            ax.scatter([250], [pred_actual], color='red', s=80, label="Predicción actual")

        ax.set_xlabel("Paciente")
        ax.set_ylabel("Valor de salida")
        # ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
        ax.grid(False)
        plt.tight_layout()

        plt.subplots_adjust(bottom=0.15) 

        return fig

    @render_widget
    def plot_media():
        d1, d2 = df1_clean(), df2_clean()
        stats_selected = input.stats()

        if not stats_selected:
            return go.Figure()  # Nada seleccionado → nada se grafica

        fig = go.Figure()
        plotted = False

        if d1 is not None and d1.shape[1] == expected_num_freqs:
            wavenumbers = pd.Series(d1.columns).astype(float)
            media = d1.mean()
            std = d1.std()
            var = d1.var()

            if "Promedio" in stats_selected:    
                fig.add_trace(go.Scatter(
                    x=wavenumbers,
                    y=media,
                    mode="lines",
                    name="Media - Grupo 1",
                    line=dict(color="blue")
                ))

            if "Desviación estándar" in stats_selected:
                fig.add_trace(go.Scatter(
                    x=wavenumbers,
                    y=media + std,
                    mode="lines",
                    name="+1 DE Grupo 1",
                    line=dict(width=0),
                    showlegend=False
                ))
                fig.add_trace(go.Scatter(
                    x=wavenumbers,
                    y=media - std,
                    mode="lines",
                    fill="tonexty",
                    name="±1 DE Grupo 1",
                    fillcolor="rgba(0,0,255,0.2)",
                    line=dict(width=0)
                ))
            if "Varianza" in stats_selected:
                fig.add_trace(go.Scatter(
                    x=wavenumbers,
                    y=var,
                    mode="lines",
                    name="Varianza - Grupo 1",
                    line=dict(color="#2361CF")
                ))

            plotted = True

        if d2 is not None and d2.shape[1] == expected_num_freqs:
            wavenumbers = pd.Series(d2.columns).astype(float)
            media = d2.mean()
            std = d2.std()
            var = d2.var()

            if "Promedio" in stats_selected:
                fig.add_trace(go.Scatter(
                    x=wavenumbers,
                    y=media,
                    mode="lines",
                    name="Media - Grupo 2",
                    line=dict(color="red")
                ))

            if "Desviación estándar" in stats_selected:
                fig.add_trace(go.Scatter(
                    x=wavenumbers,
                    y=media + std,
                    mode="lines",
                    name="+1 DE Grupo 2",
                    line=dict(width=0),
                    showlegend=False
                ))
                fig.add_trace(go.Scatter(
                    x=wavenumbers,
                    y=media - std,
                    mode="lines",
                    fill="tonexty",
                    name="±1 DE Grupo 2",
                    fillcolor="rgba(255,0,0,0.2)",
                    line=dict(width=0)
                ))
            
            if "Varianza" in stats_selected:
                fig.add_trace(go.Scatter(
                    x=wavenumbers,
                    y=var,
                    mode="lines",
                    name="Varianza - Grupo 2",
                    line=dict(color="#CF2323")
                ))

            plotted = True

        if not plotted:
            return go.Figure()

        fig.update_layout(
            title="Media por frecuencia",
            xaxis_title="Número de onda (cm⁻¹)",
            yaxis_title="Absorbancia",
            hovermode="x unified",
            legend_title="Grupo",
            margin=dict(t=40, l=50, r=50, b=50)
        )
        return fig
    
    @render.text
    @reactive.calc
    def prediccion_imagen():
        modelo_file = input["Modelo"]()
        imagen_file = input["Imagen"]()

        if modelo_file is None or imagen_file is None:
            return "Esperando archivo de modelo (.h5) e imagen..."

        try:
            # Cargar modelo
            modelo_path = modelo_file[0]["datapath"]
            model = load_any_model(modelo_path)

            # Procesar imagen
            imagen_path = imagen_file[0]["datapath"]
            img_size = model.input_shape[1:3]  # (alto, ancho)
            imagen_procesada = preparar_imagen_para_prediccion(imagen_path, img_size)

            if getattr(model, "input_shape", None) and model.input_shape[-1] == 3 and imagen_procesada.shape[-1] == 1:
                imagen_procesada = np.repeat(imagen_procesada, 3, axis=-1)

            # Hacer predicción
            pred = model.predict(imagen_procesada)[0][0]
            resultado = "Positivo (Diabetes)" if pred >= 0.5 else "Negativo (Control)"
            return f"Predicción: {resultado}"

        except Exception as e:
            return f"Error en predicción: {str(e)}"
        
    @render.data_frame
    def tabla_info_pred():
        data = {
            "Clase": [
                ui.HTML('<span style="color:blue; font-size:18px;">●</span> Control'),
                ui.HTML('<span style="color:orange; font-size:18px;">x</span> Diabetes'),
                ui.HTML('<span style="color:red; font-size:18px;">●</span> Predicción actual'),
            ],
            "Prob": [
                "83.2%",    
                "97.2%",                
                f"------"
            ]
        }
        return pd.DataFrame(data)
    
    @render.text
    def recomendaciones_prediccion():
        pred = ultima_prediccion_sigmoid()
        porcentaje = (pred * 100) if pred is not None else None
        return _generar_texto_recomendacion(porcentaje)

    
    @reactive.calc
    def img_region_bounds():
        """
        Devuelve (min_cm, max_cm) según la opción seleccionada
        en la pestaña de imágenes.
        """
        mode = input.img_region() or "completo"

        if mode == "amidaA":
            return 3000.0, 3500.0
        elif mode == "amidaI":
            return 1600.0, 1700.0
        elif mode == "amidaII":
            return 1500.0, 1560.0
        elif mode == "amidaIII":
            return 1200.0, 1500.0
        else:
            # Espectro completo (por defecto)
            return 400.0, 4000.0


    @render_widget
    @reactive.event(input.btn_plot_samples)
    def plot_samples():
        d = df_explore()
        if d is None:
            return go.Figure()

        wavenumbers = pd.Series(d.columns).astype(float)
        fig = go.Figure()

        # Índices seleccionados (máx. 5)
        sel = input.sel_indices() or []
        idxs = [int(i) for i in sel][:5]

        # 1) Graficar muestras seleccionadas
        for i in idxs:
            if 0 <= i < len(d):
                y = d.iloc[i].astype(float)
                fig.add_trace(go.Scatter(
                    x=wavenumbers,
                    y=y,
                    mode="lines",
                    name=f"Muestra {i}",
                ))

        # 2) Promedio del conjunto completo (todas las filas de d)
        mean_vals = d.astype(float).mean(axis=0)
        fig.add_trace(go.Scatter(
            x=wavenumbers,
            y=mean_vals,
            mode="lines",
            name="Promedio global",
            line=dict(color="black"),
        ))

        fig.update_layout(
            title="Muestras seleccionadas (CSV)",
            xaxis_title="Número de onda (cm⁻¹)",
            yaxis_title="Absorbancia",
            hovermode="x unified",
            margin=dict(t=40, l=50, r=50, b=50),
            legend_title="Índice",
        )
        return fig

    @render.text
    @reactive.event(input.btn_export)
    def export_status():
        d = df_explore()
        if d is None:
            msg = "Primero cargue un CSV válido con espectros FTIR."
            ui.notification_show(msg, type="error", duration=5)
            return ""

        save_dir = (input.save_dir() or "").strip()
        if not save_dir:
            msg = "Indique una ruta de salida para guardar las imágenes."
            ui.notification_show(msg, type="warning", duration=5)
            return ""
        
        p = Path(save_dir)
        if not p.exists() or not p.is_dir():
            msg = "La ruta de salida no existe o no es un directorio válido en el servidor."
            ui.notification_show(msg, type="error", duration=6)
            return ""

        prefix = (input.prefix() or "").strip()
        export_all = bool(input.chk_all())

        # Checkbox tiene prioridad
        if export_all:
            idxs = list(range(len(d)))  # todas las muestras
        else:
            sel = input.sel_indices() or []
            if not sel:
                msg = (
                    "Seleccione al menos un índice en la lista o marque "
                    "'Convertir a imagen CSV (todos los espectros)'."
                )
                ui.notification_show(msg, type="warning", duration=6)
                return ""

            idxs = [int(i) for i in sel]

        # Región seleccionada en la UI (completo o alguna Amida)
        min_cm, max_cm = img_region_bounds()

        try:
            n = export_rows_to_images(
                d,
                idxs,
                save_dir,
                prefix=prefix or "muestra",
                dpi=100,
                region=(min_cm, max_cm),
            )
            scope = "todos los espectros" if export_all else "muestras seleccionadas"
            msg = f"{n} imagen(es) guardadas en: {save_dir} (exportadas: {scope})"
            ui.notification_show(msg, type="message", duration=5)
            return ""
        except Exception as e:
            msg = f"Error al exportar: {str(e)}"
            ui.notification_show(msg, type="error", duration=None)
            return ""