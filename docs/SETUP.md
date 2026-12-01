# Setup

## Requirements

* Python 3.12 or newer (developed on 3.14). Check with `python3 --version`.
* git, pip.
* The data bundle `ui_ready_bundle/` (see [DATA.md](DATA.md)).
* No GPU needed: the 8 ResUNets run in about 0.2 s on CPU.

## Install

```bash
git clone https://github.com/Kylekad26/Maharashtra-Digital-Climate-Twin.git
cd Maharashtra-Digital-Climate-Twin
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Add the bundle

Download `ui_ready_bundle` and unzip it so that these exist:

```
ui_ready_bundle/model.pt
ui_ready_bundle/model_inference.py
ui_ready_bundle/data/forecast.npy
```

## Run

```bash
streamlit run app.py
```

Open http://localhost:8501.

## Offline check

```bash
python -m tests.test_bundle_smoke
```

Verifies that the bundle loads and districts aggregate correctly without starting Streamlit. Run it from the repository root.

To check that nothing changed in the app's numbers after an edit, run `python -m tools.verify_regression`; it compares the output of `tools/regression_check.py` with `tools/regression_baseline.txt`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: ui_ready_bundle` | The bundle folder is missing or not in the project root |
| `FileNotFoundError` for `.npy` | Bundle incomplete; re-download |
| Port 8501 in use | `streamlit run app.py --server.port 8502` |
| Map does not render | `pip install -U streamlit-folium folium` |
| Torch install is very large | Install the CPU wheel from pytorch.org |
