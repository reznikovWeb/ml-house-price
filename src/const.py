from enum import Enum


class ClassicModels(Enum):
    LINEAR_REGRESSION = "linear_regression"
    RIDGE = "ridge"
    DECISION_TREE_REGRESSOR = "decision_tree_regressor"
    RANDOM_FOREST_REGRESSOR = "random_forest_regressor"
    CATBOOST_REGRESSOR = "catboost_regressor"
    VOTING_REGRESSOR = "voting_regressor"


class NNModel(Enum):
    MLP_REGRESSOR = "mlp_regressor"
