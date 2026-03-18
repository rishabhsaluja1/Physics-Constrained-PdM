import numpy as np

def compute_physics_violation(df):

    mech_norm = df["mechanical_power"] / df["mechanical_power"].max()
    thermal_norm = df["thermal_gradient"] / df["thermal_gradient"].max()
    strain_norm = df["strain_index"] / df["strain_index"].max()

    df["physics_violation_index"] = np.abs(
        mech_norm + thermal_norm + strain_norm
    )

    return df