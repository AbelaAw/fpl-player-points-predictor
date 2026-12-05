"""Smoke test: the core project libraries import successfully."""

import joblib
import matplotlib
import numpy
import pandas
import sklearn
import streamlit


def test_core_libraries_import():
    """If the imports above succeed, the environment can load the core stack."""
    modules = (pandas, numpy, sklearn, matplotlib, streamlit, joblib)
    assert all(module is not None for module in modules)
