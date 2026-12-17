# Bento Motors vehicle price estimator

Streamlit app for UA92-333 Applied AI, Assessment 2 (Muhammad Arham Khokhar, L39983145).

The app loads the tuned Random Forest pipeline trained in the Colab notebook
(`bento_price_model.joblib`), takes a vehicle's details from the valuer and returns:

- an estimated advertised price;
- a likely range, taken from the spread of the forest's 200 trees (10th to 90th percentile);
- a "Why this price?" table of SHAP contributions in pounds, added back up to the original features;
- a warning when the estimate falls outside the price range the model was trained on.

## Files

| File | Purpose |
|---|---|
| `app.py` | the Streamlit interface |
| `bento_features.py` | feature engineering shared with the training notebook (age, miles per year, make + model) |
| `bento_price_model.joblib` | the whole scikit-learn pipeline: imputation, encoding and the forest, saved with `joblib` |
| `app_options.json` | drop-down options, defaults and the trained price range, written by the notebook |
| `requirements.txt` | the libraries Streamlit Community Cloud installs (`scikit-learn==1.6.1` matches the version that saved the model) |

## Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The notebook that trains the model and writes these files is submitted separately as
`L39983145_MuhammadArhamKhokhar_Assessment2.ipynb`.
