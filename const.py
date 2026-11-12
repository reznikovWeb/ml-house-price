from enum import Enum


class Models(Enum):
    LG_REGRESSION = "lg_regression"
    KNN = "knn"
    DECISION_TREE = "decision_tree"
    RANDOM_FOREST = "random_forest"
    VOTING = "voting"
    CATBOOST = "catboost"
    XGBOOST = "xgboost"
    DL_MODEL1 = "dl_model1"
