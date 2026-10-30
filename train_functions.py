from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from config import config
from src.data import DataLoader
from src.model import get_model


def cross_validation(config, X, y):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    split = cv.split(X, y)
    model = get_model(config)

    for i, item in enumerate(split):
        train_idx, val_idx = item

        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        # Scaling
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)

        if model:
            model.fit(X_train, y_train)
            val_preds = model.predict(X_val)
            val_score = accuracy_score(y_val, val_preds)
            print(val_score)


def train(config):
    # Load data
    train_data = DataLoader(config.paths.path_to_train_csv).prepare_data()

    X_train = train_data.drop("Survived", axis=1)
    y_train = train_data["Survived"]

    # Cross validation
    cross_validation(config, X_train, y_train)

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
