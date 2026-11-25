"""CONUS SMR siting GIS: catalogue, 90 m grid, layers, rules, scenarios, patches.

Rules, scenarios and data sources: siting/config/. System entry point: siting/README.md.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SITING_DIR = ROOT / "siting"
CONFIG_DIR = SITING_DIR / "config"
RAW_DIR = ROOT / "data/raw/siting"
RELEASE = "siting_conus_2026-09-09"
OUT_DIR = ROOT / "data/processed" / RELEASE
