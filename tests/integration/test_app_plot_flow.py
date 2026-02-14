from pathlib import Path
import re
from playwright.sync_api import Page
from shiny.run import ShinyAppProc
from shiny.playwright import controller as ctl
from utils import helpers

def test_app_explore_flow(page: Page, app: ShinyAppProc, good_csv: Path, monkeypatch):
    monkeypatch.setattr(helpers, "EXPECTED_MIN", 3)
    monkeypatch.setattr(helpers, "EXPECTED_MAX", 3)

    page.goto(app.url)
    page.locator("a[data-value='Explorar / Exportar Espectros FTIR']").click()

    up = ctl.InputFile(page, "csv_explore")
    up.set(str(good_csv))
    up.expect_complete()

    out_txt = ctl.OutputText(page, "validation_explore")
    out_txt.expect_value(re.compile(r".*CSV cargado.*", re.S), timeout=20000)

    btn = page.locator("#btn_plot_samples")
    if btn.count() and btn.is_visible():
        ctl.InputActionButton(page, "btn_plot_samples").click()

    container = page.locator("#plot_samples")
    container.wait_for(timeout=30000)

    container.locator("img, svg, canvas").first.wait_for(timeout=30000)

def test_app_analysis_plotly_flow(page: Page, app: ShinyAppProc, good_csv: Path, monkeypatch):
    monkeypatch.setattr(helpers, "EXPECTED_MIN", 3)
    monkeypatch.setattr(helpers, "EXPECTED_MAX", 3)

    page.goto(app.url)
    page.locator("a[data-value='Análisis']").click()

    if page.locator("#Archivo1").count():
        up1 = ctl.InputFile(page, "Archivo1")
        up1.set(str(good_csv))
        up1.expect_complete()
    if page.locator("#Archivo2").count():
        up2 = ctl.InputFile(page, "Archivo2")
        up2.set(str(good_csv))
        up2.expect_complete()

    btn_media = page.locator("#btn_plot_media")
    if btn_media.count() and btn_media.is_visible():
        ctl.InputActionButton(page, "btn_plot_media").click()

    btn_samples = page.locator("#btn_plot_samples")
    if btn_samples.count() and btn_samples.is_visible():
        ctl.InputActionButton(page, "btn_plot_samples").click()

    page.locator("#plot_media .plot-container.plotly").first.wait_for(timeout=30000)
    page.locator("#plot_media svg, #plot_media canvas, #plot_media img").first.wait_for(timeout=30000)
