def compute_physics_features(df):

    df["mechanical_power"] = df["torque"] * df["rpm"]

    df["thermal_gradient"] = df["process_temp"] - df["air_temp"]

    df["strain_index"] = df["tool_wear"] * df["torque"]

    df["thermal_load_ratio"] = df["process_temp"] / (df["air_temp"] + 1)

    return df