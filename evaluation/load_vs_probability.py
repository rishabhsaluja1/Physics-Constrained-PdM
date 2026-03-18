import matplotlib.pyplot as plt
import numpy as np


def plot_load_vs_probability(model, X_test, df_test):

    prob = model.predict_proba(X_test)[:,1]

    load = (
        df_test["mechanical_power"] +
        df_test["thermal_gradient"] +
        df_test["strain_index"]
    )

    plt.figure()

    plt.scatter(load, prob, alpha=0.3)

    # trend line
    z = np.polyfit(load, prob, 1)
    p = np.poly1d(z)

    plt.plot(load, p(load), color="red", linewidth=2)

    plt.xlabel("Combined Mechanical Load")
    plt.ylabel("Predicted Failure Probability")

    plt.title("Mechanical Load vs Predicted Failure Risk")

    plt.tight_layout()

    plt.show()