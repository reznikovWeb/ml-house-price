from pathlib import Path

from config import config
from train_functions import run


def main():
    predictions = run(config)

    # Save predictions
    result_dir = Path("result")
    result_dir.mkdir(parents=True, exist_ok=True)

    predictions.to_csv(result_dir / "submission.csv", index=False)


if __name__ == "__main__":
    main()
