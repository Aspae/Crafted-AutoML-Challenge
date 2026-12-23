import numpy as np

from classesProblems import Classes

def is_onehot(y):
    """
    Tell if a solution is a multiclass problem coded in one-hot.

    :param y: Content of the .solution file (array-like).
    :return: True for a 0/1 matrix with at least 2 columns and exactly one 1 per row.
    """
    y = np.asarray(y)
    return y.ndim == 2 and y.shape[1] > 1 and np.isin(y, (0, 1)).all() and (y.sum(axis=1) == 1).all()


def getTypeProblem(y):
    """
    Find the type of problem from the content of the .solution file.

    A matrix with exactly one 1 per row is a multiclass problem (one-hot), any other 0/1 matrix is
    multi-label. A single column with 2 values is binary, integers with at most 20 distinct values
    are classes, anything else is a regression.

    :param y: Content of the .solution file (array-like).
    :return: Type of problem (Classes enum).
    """
    y = np.asarray(y)
    if y.ndim == 2 and y.shape[1] > 1:
        if is_onehot(y):
            return Classes.Multi_class
        else:
            return Classes.Multi_label

    y = y.ravel()
    n_values = len(np.unique(y))

    if n_values == 2:
        return Classes.Binary

    if np.allclose(y, np.round(y)) and n_values <= 20:
        return Classes.Multi_class

    return Classes.Regression