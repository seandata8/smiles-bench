#### Preamble ####
# Purpose: The project's folders, worked out from where this file is, so scripts run from any folder, and where
#          Google Chrome is (for the 3D pictures)
# Author: Sean Murphy
# Date: 11 November 2026
# Pre-requisites: none

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # src/smiles_bench/paths.py -> project root

SIMULATED_DATA = ROOT / "data" / "00-simulated_data"
RAW_DATA = ROOT / "data" / "01-raw_data"
ANALYSIS_DATA = ROOT / "data" / "02-analysis_data"

RESPONSES = RAW_DATA / "responses"  # one JSON file per model response

# Google Chrome, run headless to draw the 3D pictures (scripts/15 and 23): the CHROME environment variable if it is set
# (e.g. on Linux, CHROME=$(which google-chrome)), else where macOS installs it
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
