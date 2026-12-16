"""
PCM Thermal Storage Predictor - Launcherhttp://localhost:8501
==========================================
Just run:  python run.pyhttp://localhost:8501
Or double-click this file in your file explorer.

The app opens automatically in your browser.
"""

import os
import sys
import socket
import subprocess

# Always work from the folder where this file lives
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)

print("=" * 56)
print("  PCM Thermal Storage Predictor")
print("  Paraffin Charging & Discharging Time Prediction")
print("=" * 56)

# ── Step 1: Check / train model ──────────────────────────────
if not os.path.exists(os.path.join(HERE, "models", "rf_optimised.pkl")):
    print("\n  Model files not found.")
    print("  Training model now (runs once, ~3-5 minutes)...")
    print("-" * 56)
    result = subprocess.run([sys.executable, "stage2_ml_pipeline.py"])
    if result.returncode != 0:
        print("\n  ERROR: Training failed.")
        print("  Please check stage2_ml_pipeline.py for errors.")
        input("\n  Press Enter to exit...")
        sys.exit(1)
    print("\n  Model trained successfully!")
else:
    print("\n  Model files found. Ready to launch.")

# ── Step 2: Find a free port ─────────────────────────────────
def free_port(start=8501):
    for p in range(start, start + 10):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.1)
            if s.connect_ex(("localhost", p)) != 0:
                return p
    return start

port = free_port()

print(f"\n  Starting app on http://localhost:{port}")
print("  Your browser will open automatically.")
print("  Press Ctrl+C here to stop the app.")
print("=" * 56 + "\n")

# ── Step 3: Launch Streamlit ─────────────────────────────────
subprocess.run([
    sys.executable, "-m", "streamlit", "run",
    os.path.join(HERE, "app.py"),
    "--server.port",              str(port),
    "--server.headless",          "false",
    "--browser.gatherUsageStats", "false",
    "--server.runOnSave",         "false",
])
