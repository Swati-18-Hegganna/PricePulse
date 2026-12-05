import pandas as pd

def test_dataset_has_required_columns():
    data = pd.read_csv("data/retail_pricing_data.csv")
    required = {
        "category", "season", "base_price", "competitor_price",
        "inventory", "demand", "discount_rate", "suggested_price"
    }
    assert required.issubset(data.columns)
    assert len(data) >= 1000
    assert (data["base_price"] > 0).all()
    assert (data["suggested_price"] > 0).all()
