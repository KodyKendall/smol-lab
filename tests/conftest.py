import os, sys
# Keep the model list fixed: don't pick up the developer's own converted nanochat runs.
os.environ.setdefault("SMOL_LAB_NANOCHAT_DIR", os.path.join(os.path.dirname(__file__), "no-nanochat-runs"))
sys.path.insert(0, os.path.dirname(__file__))
