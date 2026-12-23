import dataExtract
import preProcessor
import numpy as np
from modelSelection import best_model, eval_model, SCORING, _stack
import typeProblem
from const import EVAL_METRICS
import utils

class AutoML:

    def __init__(self):
        self.model = None
        self.report = None
        self.test_scores = None
        self.type_problem = None
        self.onehot = False
        self.n_cols = None

    def fit(self, data_dest: str):
        """
        Load the data, find the type of problem, select the best model and refit it on all the data.

        A multiclass problem coded in one-hot is learned on class numbers; predict() converts back.
        The test scores are measured before the final refit, so the test set is never trained on
        when they are computed.

        :param data_dest: Path of the data (prefix of the .data / .solution files).
        """
        X = dataExtract.getDataRaw(data_dest)
        y = np.asarray(dataExtract.getDataSolution(data_dest))
        self.type_problem = typeProblem.getTypeProblem(y)
        self.onehot = typeProblem.is_onehot(y)
        if self.onehot:
            self.n_cols = y.shape[1]
            y = y.argmax(axis=1)
        print(f"Type of problem identified : {self.type_problem}")

        X_train, X_val, X_test, y_train, y_val, y_test = preProcessor.train_val_test_split(X, y)

        self.model, self.report = best_model(self.type_problem, X_train, X_val, y_train, y_val)

        self.test_scores = eval_model(self.model, X_test, y_test, EVAL_METRICS[self.type_problem])
        self.test_scores = utils.deleteNegEstimator(self.test_scores)

        X_all = _stack(_stack(X_train, X_val), X_test)
        self.model.fit(X_all, np.concatenate([y_train, y_val, y_test], axis=0))

    def eval(self):
        """
        Print the test score of the final model and the validation ranking of all the candidates.

        :return: Validation scores of the best model, {metric name: score}.
        """
        if self.report is None:
            raise RuntimeError("Call fit() before eval().")

        print("=== Final model, score on the test set (measured before the refit on 100% of the data) ===")
        print(self.report[0]["name"], self.test_scores)

        print("\n=== Model selection (validation set, before the final refit) ===")
        sign = -1 if SCORING[self.type_problem].startswith("neg_") else 1
        for rank, entry in enumerate(self.report, start=1):
            print(rank, entry["name"], "| cv:", round(sign * entry["cv_score"], 4), "| val:",
                  entry["val_scores"])

        return self.report[0]["val_scores"]

    def predict(self, data_dest: str):
        """
        Predict the targets of a dataset.

        :param data_dest: Path of the data (prefix of the .data file, no .solution needed).
        :return: Array with the same shape as the .solution file (one-hot for a one-hot multiclass problem).
        """
        X = dataExtract.getDataRaw(data_dest)
        pred = self.model.predict(X)
        if self.onehot:
            pred = np.eye(self.n_cols, dtype=int)[pred]
        return pred

_instance = AutoML()

fit = _instance.fit
eval = _instance.eval
predict = _instance.predict