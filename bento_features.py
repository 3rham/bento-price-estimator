"""Feature engineering shared by the training notebook and the Streamlit app."""


def add_features(df, ref_year):
    """Add vehicle_age, mileage_per_year and make_model, then drop the columns they replace."""
    df = df.copy()
    is_new = df["vehicle_condition"].eq("NEW")
    year = df["year_of_registration"].where(~(is_new & df["year_of_registration"].isna()), ref_year)
    df["vehicle_age"] = (ref_year - year).clip(lower=0)
    df["mileage_per_year"] = (df["mileage"] / (df["vehicle_age"] + 0.5)).clip(upper=60_000)
    make = df["standard_make"].fillna("Unknown").astype(str)
    model = df["standard_model"].fillna("Unknown").astype(str)
    df["make_model"] = make + " " + model
    return df.drop(columns=["year_of_registration", "standard_model"])
