from shiny import ui
from shinywidgets import output_widget


analysis_tab = ui.nav_panel("Análisis",
    ui.tags.style("""
        #plot_media {
            height: 65vh;  
        }
    """),

    ui.layout_columns(
        ui.card(
            ui.card_header("Análisis"),
            ui.layout_sidebar(
                ui.sidebar(
                    "Opciones",
                    ui.input_file("Archivo1", "Archivo CSV - Grupo 1", accept=[".csv"]),
                    ui.input_file("Archivo2", "Archivo CSV - Grupo 2", accept=[".csv"]),
                    ui.input_checkbox_group(
                        "stats", 
                        "Estadísticas resumidas",
                        choices=["Promedio", "Desviación estándar", "Varianza"],
                        selected=["Promedio", "Desviación estándar"]
                    ),
                    ui.output_data_frame("summary1"),
                    ui.output_data_frame("summary2"),
                    ui.output_text_verbatim("validation1", placeholder=True),
                    ui.output_text_verbatim("validation2", placeholder=True),
                ),
                # Esta gráfica ahora respetará el CSS definido arriba
                output_widget("plot_media"),
            )
        ),
    ),
)