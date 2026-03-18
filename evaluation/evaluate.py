from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
from sklearn.metrics import recall_score
def evaluate(model,X_test,y_test):

    pred = model.predict(X_test)

    acc = accuracy_score(y_test,pred)

    f1 = f1_score(y_test,pred)

    recall = recall_score(y_test, pred)

    tn,fp,fn,tp = confusion_matrix(y_test,pred).ravel()

    fnr = fn/(fn+tp)

    return acc,f1,fnr,recall