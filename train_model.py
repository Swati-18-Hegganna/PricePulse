import pandas as pd
from src.model import train_models

if __name__ == "__main__":
    data = pd.read_csv("data/retail_pricing_data.csv")
    model, name, metrics, importance, comparison = train_models(data)
    print(f"Selected model: {name}")
    print("\nEvaluation metrics:")
    print(metrics)
    print("\nModel comparison:")
    print(comparison.to_string(index=False))
    print("\nTop feature importance:")
    print(importance.to_string(index=False))
