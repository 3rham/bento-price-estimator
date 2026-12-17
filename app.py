"""Bento Motors vehicle price estimator (Streamlit)."""
import json

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

st.set_page_config(page_title="Bento Motors price estimator", layout="centered")

LABELS = {"mileage": "Mileage", "vehicle_age": "Age", "mileage_per_year": "Miles per year",
          "vehicle_condition": "New or used", "fuel_type": "Fuel type", "body_type": "Body type",
          "standard_colour": "Colour", "crossover_car_and_van": "Crossover", "standard_make": "Make",
          "make_model": "Model"}


@st.cache_resource
def load_artifacts():
    with open("app_options.json") as handle:
        options = json.load(handle)
    model = joblib.load("bento_price_model.joblib")
    explainer = shap.TreeExplainer(model.named_steps["model"])
    return model, explainer, options


model, explainer, options = load_artifacts()


def original_feature(column):
    # map an encoded column (fuel_type_Diesel) back to the feature it came from
    for feature in sorted(options["features"], key=len, reverse=True):
        if column == feature or column.startswith(feature + "_"):
            return feature
    return column


def pick(label, choices, default, where):
    return where.selectbox(label, choices, index=choices.index(default) if default in choices else 0)


st.title("Bento Motors vehicle price estimator")
st.caption("Decision support for valuers. The estimate is a starting point and can always be overridden.")

left, right = st.columns(2)
makes = sorted(options["makes"])
make = pick("Make", makes, options["default_make"], left)
vehicle_model = pick("Model", options["makes"][make], options["default_models"].get(make), right)
condition = left.radio("Condition", ["USED", "NEW"], horizontal=True)
year = right.number_input("Year of registration", min_value=1990, max_value=options["ref_year"],
                          value=options["ref_year"] - 4, disabled=condition == "NEW")
mileage = left.number_input("Mileage", min_value=0, max_value=300_000, value=30_000, step=1_000)
fuel = pick("Fuel type", options["fuel_types"], options["defaults"]["fuel_type"], right)
body = pick("Body type", options["body_types"], options["defaults"]["body_type"], left)
colour = pick("Colour", options["colours"], options["defaults"]["standard_colour"], right)
crossover = st.checkbox("Crossover car and van")

if st.button("Estimate price", type="primary"):
    vehicle = pd.DataFrame([{
        "mileage": float(mileage),
        "year_of_registration": np.nan if condition == "NEW" else float(year),
        "vehicle_condition": condition,
        "fuel_type": fuel,
        "body_type": body,
        "standard_colour": colour,
        "crossover_car_and_van": str(crossover),
        "standard_make": make,
        "standard_model": vehicle_model,
    }])
    estimate = float(model.predict(vehicle)[0])

    # the spread of the individual trees gives a range around the estimate
    encoded = model[:-1].transform(vehicle)
    tree_predictions = np.array([tree.predict(encoded)[0] for tree in model.named_steps["model"].estimators_])
    low, high = np.percentile(tree_predictions, [10, 90])

    st.metric("Estimated price", f"£{estimate:,.0f}")
    st.write(f"Likely range: **£{low:,.0f} to £{high:,.0f}** (the middle 80% of the model's trees).")
    st.caption(f"On unseen vehicles the model's typical error was about {options['typical_error_pct']}%.")
    if not options["low_price"] <= estimate <= options["high_price"]:
        st.warning("This estimate is outside the price range the model was trained on. Refer to a specialist valuer.")
    if condition == "NEW" and mileage > 500:
        st.info("A new vehicle would normally show delivery mileage only. Check the mileage entered.")

    # why this price? SHAP contributions, added back up to the original features
    names = model.named_steps["prep"].get_feature_names_out()
    contributions = pd.Series(np.ravel(explainer.shap_values(encoded)), index=names)
    grouped = contributions.groupby(contributions.index.map(original_feature)).sum()
    top = grouped.reindex(grouped.abs().sort_values(ascending=False).index).head(6)
    base = float(np.ravel(explainer.expected_value)[0])
    effects = [f"{'+' if v >= 0 else '−'}£{abs(v):,.0f}" for v in top.values]
    st.subheader("Why this price?")
    st.caption(f"The model starts from its average estimate of £{base:,.0f}. "
               "These features moved this vehicle's estimate the most:")
    st.table(pd.DataFrame({"Feature": [LABELS.get(f, f) for f in top.index], "Effect on price": effects})
             .set_index("Feature"))
