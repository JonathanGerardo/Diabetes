from shiny import ui
from shinywidgets import output_widget


imagen_tab = ui.nav_panel("Explorar / Exportar Espectros FTIR",
    ui.tags.style("""
        #plot_samples {
            height: 104vh;  
        }
    """),
    
    ui.layout_columns(
        ui.card(
            ui.card_header("Explorar espectros FTIR"),
            ui.layout_sidebar(
                ui.sidebar(
                    ui.h4("Cargar y preparar CSV"),
                    ui.input_file("csv_explore", "CSV de espectros", accept=[".csv"]),
                    ui.output_text_verbatim("validation_explore"),
                    ui.hr(),

                    ui.h5("Graficar muestras (máx. 5 por índice)"),
                    ui.input_selectize(
                        "sel_indices", "Índices disponibles",
                        choices=[], multiple=True, options={"maxItems": 5},
                    ),

                    ui.input_action_button("btn_plot_samples", "Graficar"),

                    ui.hr(),
                    ui.h5("Exportar a imágenes (opcional)"),
                    ui.input_checkbox(
                        "chk_all", "Convertir a imagen CSV (todos los espectros)", value=False
                    ),
                    ui.input_radio_buttons(
                        "img_region",
                        "Rango del espectro",
                        choices={
                            "completo": "Espectro completo (400-4000 cm⁻¹)",
                            "amidaA": "Amida A (3000-3500 cm⁻¹)",
                            "amidaI": "Amida I (1600-1700 cm⁻¹)",
                            "amidaII": "Amida II (1500-1560 cm⁻¹)",
                            "amidaIII": "Amida III (1200-1500 cm⁻¹)",
                        },
                        selected="completo",
                    ),
                    ui.input_text(
                        "prefix", "Etiqueta para nombres (ej. grupoA)", placeholder="muestra"
                    ),
                    ui.input_text(
                        "save_dir", "Ruta de salida (en el servidor que ejecuta la app)"
                    ),
                    ui.input_action_button("btn_export", "Exportar imágenes"),
                    #ui.output_text_verbatim("export_status"),
                    ui.output_text("export_status"),
                ),
                output_widget("plot_samples"),
            )
        ),
    ),
)