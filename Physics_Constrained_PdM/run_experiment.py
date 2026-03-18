def run_experiment():
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from evaluation.load_vs_probability import plot_load_vs_probability
    from explainability.shap_analysis import run_shap_analysis
    from data.data_loader import load_dataset
    from features.feature_eng import compute_physics_features
    from models.baseline import train_baseline
    from evaluation.evaluate import evaluate
    from features.physics_features import compute_physics_violation
    import os 
    df = load_dataset()

    df = compute_physics_features(df)
    df = compute_physics_violation(df)

    # encoding machine type
    df["Type"] = df["Type"].map({
        "L": 0,
        "M": 1,
        "H": 2
    })
    X = df.drop("failure", axis=1)
    y = df["failure"]   

    
    import pickle
    os.makedirs("models", exist_ok=True)    

    X_train,X_test,y_train,y_test = train_test_split(
        X,y,test_size=0.2,random_state=42
    )

    train_index = X_train.index
    test_index = X_test.index #saving indices for further use, as after scaling train and test datasets become arrays from dataframes

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    with open("models/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open("models/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)


    model = train_baseline(X_train,y_train)

    acc,f1,fnr,recall = evaluate(model,X_test,y_test)

    print("Baseline Results")
    print("Accuracy:",acc)
    print("F1:",f1)
    print("False Negative Rate:",fnr)
    print("Recall: ", recall)

    from evaluation.evaluate_pvi import compute_pvi
    baseline_pvi = compute_pvi(model, X_test, df.loc[test_index])
    print("Baseline Physics Violation Index:", baseline_pvi)

    from training.train_physics_model import train_physics_xgboost
    from evaluation.evaluate_physics import evaluate_physics


    # Train physics model
    physics_model = train_physics_xgboost(
        X_train,
        y_train
    )

    # shap analysis
    feature_names = X.columns

    run_shap_analysis(
        physics_model,
        X_train,
        feature_names
    )

    plot_load_vs_probability(
        physics_model,
        X_test,
        df.loc[test_index]
    )

    # Evaluate physics model
    acc_p, f1_p, recall_p, fnr_p = evaluate_physics(
        physics_model,
        X_test,
        y_test,
        df.loc[test_index]
    )
    physics_pvi = compute_pvi(physics_model, X_test, df.loc[test_index])


    print("\nPhysics Model Results")

    print("Accuracy:", acc_p)
    print("F1:", f1_p)
    print("False Negative Rate:", fnr_p)
    print("Recall:", recall_p)
    print("Physics Model PVI:", physics_pvi)


    import matplotlib.pyplot as plt

    models = ["Baseline", "Physics-Guided"]
    fnr_values = [f1, f1_p]

    plt.figure()

    plt.bar(models, fnr_values)

    plt.title("False Negative Rate Comparison")
    plt.ylabel("False Negative Rate")
    plt.xlabel("Model")

    plt.show()

    with open("results/metrics.txt", "w") as f:
        f.write("MODEL COMPARISON \n\n")

        f.write("Baseline Model:\n")
        f.write(f"Accuracy: {acc}\n")
        f.write(f"Recall: {recall}\n")
        f.write(f"FNR: {fnr}\n")
        f.write(f"PVI: {baseline_pvi}\n\n")

        f.write("Physics Model:\n")
        f.write(f"Accuracy: {acc_p}\n")
        f.write(f"Recall: {recall_p}\n")
        f.write(f"FNR: {fnr_p}\n")
        f.write(f"PVI: {physics_pvi}\n")