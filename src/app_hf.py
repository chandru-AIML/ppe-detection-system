"""
Entry point for Hugging Face Spaces
"""

import sys
from pathlib import Path

# Ensure model file is in correct location
model_path = Path("best.pt")
if not model_path.exists():
    print("ERROR: Model file 'best.pt' not found!")
    print("Please upload your trained model to the Space")
    sys.exit(1)

# Run Streamlit app
import streamlit.web.cli as stcli

if __name__ == '__main__':
    sys.argv = ["streamlit", "run", "streamlit_app.py", "--server.port=7860"]
    sys.exit(stcli.main())