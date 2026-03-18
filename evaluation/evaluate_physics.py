from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, recall_score


def evaluate_physics(model, X_test, y_test, df_test):

    prob = model.predict_proba(X_test)[:,1]

    load = (
        df_test["mechanical_power"] +
        df_test["thermal_gradient"] +
        df_test["strain_index"]
    )

    load_norm = load / load.max()

    threshold = 0.38 - 0.15 * load_norm

    pred = (prob > threshold).astype(int)

    acc = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred)

    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()

    recall = tp / (tp + fn)
    fnr = fn / (fn + tp)

    return acc, f1, recall, fnr
