from xgboost import XGBClassifier
from collections import Counter
import pickle
import os 

def train_physics_xgboost(X_train, y_train):
    counter = Counter(y_train)
    scale_pos_weight = counter[0] / counter[1]
    model = XGBClassifier(
        n_estimators=700,
        max_depth=8,
        learning_rate=0.03,
        subsample=0.9,
        colsample_bytree=0.9,
        scale_pos_weight=scale_pos_weight,
        monotone_constraints=(0,0,0,0,0,1,1,1,1),
        random_state=42
    )
    model.fit(X_train, y_train)
    os.makedirs("models", exist_ok=True)
    with open("models/physics_model.pkl", "wb") as f:
        pickle.dump(model, f)
    
    return model