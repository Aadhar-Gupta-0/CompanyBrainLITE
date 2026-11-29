#!/usr/bin/env sh
# Start Company Brain Lite (installs the libraries the first time).
cd "$(dirname "$0")"
python3 -m pip install -q -r requirements.txt
python3 -m streamlit run app.py
