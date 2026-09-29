# Maharashtra Digital Climate Twin

## Run

From the project directory:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

The app uses the supplied `ui_ready_bundle/model_inference.py` implementation
for model loading and prediction. Select a year, sample index, and variable to
view district averages. Selecting a district shows the valid model grid cells
(`27 x 37`, approximately 25 km resolution) that fall inside its boundary.
