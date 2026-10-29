from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from config import config
from src.data import DataLoader


def cross_validation(config, model, X, y):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    split = cv.split(X, y)
    for X_train_k, y_train_k in split:
        print(y_train)


def train(config):
    # Load data
    train_data = DataLoader(config.paths.path_to_train_csv).prepare_data()
    X_train = train_data.drop("Survived", axis=1)
    y_train = train_data["Survived"]

    # Scaler
    scaler = StandardScaler()
    scaler.fit(X_train)
    X_train = scaler.transform(X_train)

    # Model
    model = LogisticRegression()
    # Train

    # Cross validation
    best_model = cross_validation(config, model, X_train, y_train)

    #  scores = []
    # scores = cross_val_score(
    #     estimator=model,
    #     X=X_train,
    #     y=y_train,
    #     cv=config.cross_val.k,
    #     scoring=config.cross_val.scoring,
    # )
    # print(scores)


if __name__ == "__main__":
    train(config)
