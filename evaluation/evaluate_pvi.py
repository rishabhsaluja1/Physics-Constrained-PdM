import numpy as np
from scipy.stats import spearmanr


def compute_pvi(model, X_test, df_test):

    prob = model.predict_proba(X_test)[:,1]

    load = (
        df_test["mechanical_power"] +
        df_test["thermal_gradient"] +
        df_test["strain_index"]
    )
    

    corr, _ = spearmanr(load, prob)

    return corr