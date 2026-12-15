from dataclasses import dataclass, field

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class DlModel1(nn.Module):
    def __init__(self, in_features, out_features=1, hidden=8):
        super().__init__()
        self.linear_layer_stack = nn.Sequential(
            nn.Linear(in_features=in_features, out_features=hidden),
            nn.ReLU(),
            nn.Linear(in_features=hidden, out_features=hidden),
            nn.ReLU(),
            nn.Linear(in_features=hidden, out_features=out_features),
        )

    def forward(self, x):
        return self.linear_layer_stack(x)


class MLP(nn.Module):
    def __init__(self, in_features, out_features=1, hidden=(128, 64), p_drop=0.3):
        super().__init__()
        layers = []
        prev = in_features
        for h in hidden:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(p_drop),
            ]
            prev = h
        layers += [nn.Linear(prev, out_features)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


@dataclass(kw_only=True, repr=False, eq=False)
class TorchClassifier(ClassifierMixin, BaseEstimator):
    model_class: type[nn.Module]
    model_params: dict = field(default_factory=dict)
    epochs: int
    batch_size: int
    learning_rate: float
    random_state: int

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        # Sklearn requirement
        self.n_features_in_ = X.shape[1]
        self.classes_ = np.unique(y)

        self.train(X, y.reshape(-1, 1))
        # Сохранённый pipeline можно загрузить и в окружении без CUDA.
        self.model_.cpu()

        return self

    def train(self, X, y):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(self.random_state)

        self.model_ = self.model_class(
            in_features=X.shape[1],
            **self.model_params,
        )
        self.model_.to(device)

        X = torch.tensor(X, dtype=torch.float32).to(device=device)
        y = torch.tensor(y, dtype=torch.float32).to(device=device)

        dataset = TensorDataset(X, y)
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(self.random_state),
        )
        optimizer = torch.optim.AdamW(
            self.model_.parameters(),
            lr=self.learning_rate,
            weight_decay=1e-4,
        )
        loss_fn = nn.BCEWithLogitsLoss()

        for _ in range(self.epochs):
            self.model_.train()

            for X_batch, y_batch in loader:
                optimizer.zero_grad()
                logits = self.model_(X_batch)
                loss = loss_fn(logits, y_batch)
                loss.backward()
                optimizer.step()

    def predict_proba(self, X):
        check_is_fitted(self, "model_")
        X = np.asarray(X, dtype=np.float32)
        self.model_.eval()
        with torch.no_grad():
            logits = self.model_(torch.tensor(X, dtype=torch.float32))
            probabilities = torch.sigmoid(logits).numpy().ravel()
        return np.column_stack((1 - probabilities, probabilities))

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]
