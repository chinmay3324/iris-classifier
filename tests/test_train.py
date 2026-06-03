from src.train import model, x_test, y_test
from sklearn.metrics import accuracy_score

def test_model_accuracy():
    y_pred = model.predict(x_test)
    acc = accuracy_score(y_test, y_pred)
    assert acc >= 0.9