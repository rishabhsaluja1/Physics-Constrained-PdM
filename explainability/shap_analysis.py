import shap
import matplotlib.pyplot as plt
import pandas as pd


def run_shap_analysis(model, X_train, feature_names):

    explainer = shap.TreeExplainer(model)

    shap_values = explainer.shap_values(X_train)

    X_df = pd.DataFrame(X_train, columns=feature_names)

    import matplotlib.pyplot as plt

    # Beeswarm
    shap.summary_plot(shap_values, X_df, show=False)
    plt.savefig("results/plots/shap_beeswarm.png", bbox_inches='tight')
    plt.close() 

    # Bar plot
    shap.summary_plot(shap_values, X_df, plot_type="bar", show=False)
    plt.savefig("results/plots/shap_bar.png", bbox_inches='tight')
    plt.close()
    
    return shap_values