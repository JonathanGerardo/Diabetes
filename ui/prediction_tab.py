from shiny import ui

prediction_tab = ui.nav_panel("Predicción con imagen",
    ui.layout_columns(
        ui.card(
            ui.card_header("Amida A"),
            ui.layout_sidebar(
                ui.sidebar(
                    "Opciones",
                    ui.input_file("Modelo", "Escoger modelo", accept=[".h5", ".keras"]),
                    ui.input_file("Imagen", "Escoger imagen", accept=[".jpg", ".png", ".jpeg"]),
                    ui.output_data_frame("tabla_info_pred"),
                ),
                ui.card(  
                    ui.output_plot("plot_prob_img"),
                    style="background-color: #f8f9fa; padding: 15px; border-radius: 10px;"
                ),
                ui.output_text_verbatim("prediccion_imagen"),
                ui.output_text("recomendaciones_prediccion") 
            )
        ),
    ),
)
