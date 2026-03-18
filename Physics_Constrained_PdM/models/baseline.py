from xgboost import XGBClassifier
from collections import Counter

def train_baseline(X_train,y_train):

    # Count class distribution
    counter = Counter(y_train)

    non_failure = counter[0]
    failure = counter[1]

    model = XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42
    )

    model.fit(X_train,y_train)

    return model