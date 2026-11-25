"""Integrated data-center-anchored SMR commercialisation model.

Four derived tables (anchor-demand envelope, SMR candidate sites, delivery edges, uncertainty priors) feed a
site-edge project evaluator and the national central planner; Monte Carlo runs propagate the priors.
Configuration: config/integrated/.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = ROOT / "config" / "integrated"
