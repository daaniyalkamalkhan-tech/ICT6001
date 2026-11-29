import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
MODEL = os.path.join(ROOT, "models", "phishx_xgb.joblib")
