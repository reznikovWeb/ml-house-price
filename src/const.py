from enum import Enum


class ClassicModels(Enum):
    LG_REGRESSION = "lg_regression"
    LINEAR_REGRESSION = "linear_regression"
    RIDGE = "ridge"
    KNN = "knn"
    DECISION_TREE = "decision_tree"
    DECISION_TREE_REGRESSOR = "decision_tree_regressor"
    RANDOM_FOREST = "random_forest"
    RANDOM_FOREST_REGRESSOR = "random_forest_regressor"
    VOTING = "voting"
    CATBOOST = "catboost"
    CATBOOST_REGRESSOR = "catboost_regressor"
    XGBOOST = "xgboost"


class NNModel(Enum):
    MLP = "mlp"
    MLP_REGRESSOR = "mlp_regressor"
