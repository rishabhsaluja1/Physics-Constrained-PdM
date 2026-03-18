from ucimlrepo import fetch_ucirepo
import pandas as pd

def load_dataset():

    dataset = fetch_ucirepo(id=601)

    X = dataset.data.features
    y = dataset.data.targets["Machine failure"]

    df = pd.concat([X,y],axis=1)

    # renaming for ease
    df = df.rename(columns={
        "Air temperature":"air_temp",
        "Process temperature":"process_temp",
        "Rotational speed":"rpm",
        "Torque":"torque",
        "Tool wear":"tool_wear",
        "Machine failure":"failure"
    })

    # Drop unnecessary identifiers
    df = df.drop(columns=["UDI", "Product ID"], errors="ignore")

    return df