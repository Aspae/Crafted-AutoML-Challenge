import dataExtract
import preProcessor
from modelSelection import best_model, eval_model, SCORING
import typeProblem
from const import EVAL_METRICS
import utils

class AutoML:

    def __init__(self):
        self.model = None
        self.report = None
        self.test_scores = None
        self.type_problem = None

    def fit(self, data_dest: str):
        X = dataExtract.getDataRaw(data_dest)
        y = dataExtract.getDataSolution(data_dest)
        self.type_problem = typeProblem.getTypeProblem(y)
        print(f"Type of problem identified : {self.type_problem}")

        X_train, X_val, X_test, y_train, y_val, y_test = preProcessor.train_val_test_split(X, y)

        self.model, self.report = best_model(self.type_problem, X_train, X_val, y_train, y_val)

        self.test_scores = eval_model(self.model, X_test, y_test, EVAL_METRICS[self.type_problem])
        self.test_scores = utils.deleteNegEstimator(self.test_scores)

    def eval(self):
        if self.report is None:
            raise RuntimeError("Call fit() before eval().")

        print("=== Final model (trained on train + val), score on the test set ===")
        print(self.report[0]["name"], self.test_scores)

        print("\n=== Model selection (validation set, before the final refit) ===")
        sign = -1 if SCORING[self.type_problem].startswith("neg_") else 1
        for rank, entry in enumerate(self.report, start=1):
            print(rank, entry["name"], "| cv:", round(sign * entry["cv_score"], 4), "| val:",
                  entry["val_scores"])

        return self.report[0]["val_scores"]

    def predict(self, data_dest: str):
        X = dataExtract.getDataRaw(data_dest)
        return self.model.predict(X)  

_instance = AutoML()

fit = _instance.fit
eval = _instance.eval
predict = _instance.predict