from pathlib import Path
from shiny import App, ui
from server.logic import server
from ui.analysis_tab import analysis_tab
from ui.prediction_tab import prediction_tab
from ui.imagen_tab import imagen_tab

app_dir = Path(__file__).parent

# Encabezado y estilos fuera de page_navbar
app_ui = ui.page_fluid(
    ui.tags.link(rel="shortcut icon", href="favicon.ico"),
    ui.tags.style(
        """
        body {
            margin: 20px;
            font-family: 'Segoe UI', sans-serif;
        }
        .custom-header {
            background-color: #004080;
            color: white;
            padding: 20px;
            text-align: center;
            font-size: 28px;
            font-weight: bold;
        }
        .custom-footer {
            background-color: #f0f0f0;
            color: #333;
            padding: 10px;
            text-align: center;
            font-size: 14px;
            margin-top: 40px;
            border-top: 1px solid #ccc;
        }
        """
    ),
    ui.tags.div("Sistema de Detección de Diabetes", class_="custom-header"),

    # Contenido de navegación
    ui.page_navbar(
        analysis_tab,
        prediction_tab,
        imagen_tab,
        title="Detección de diabetes",
        id="page"
    ),

    ui.tags.div("© 2025 Sistema de Análisis Biomédico. Todos los derechos reservados.", class_="custom-footer"),
)

app = App(app_ui, server, static_assets=app_dir / "www")