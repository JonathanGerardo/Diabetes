from pathlib import Path
import pandas as pd
import pytest
from playwright.sync_api import Page
from shiny.run import ShinyAppProc
from shiny.playwright import controller as ctl
import re

@pytest.fixture
def good_csv(tmp_path: Path) -> Path:
    df = pd.DataFrame({
        "100.0": [1.0, 1.1, 0.9],
        "101.0": [2.0, 2.1, 1.9],
        "102.0": [3.0, 3.1, 2.9],
    })
    p = tmp_path / "good.csv"
    df.to_csv(p, index=False)
    return p

def test_app_validation_flow(page: Page, app: ShinyAppProc, good_csv: Path):
    page.goto(app.url)

    up = ctl.InputFile(page, "Archivo1")
    up.set(str(good_csv))
    up.expect_complete()

    out_txt = ctl.OutputText(page, "validation1")

    pattern = re.compile(r".*Se esperaban 3736[\-\u2013]3740 columnas.*", re.S)
    out_txt.expect_value(pattern, timeout=15000)