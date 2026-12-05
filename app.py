import streamlit as st
import pandas as pd
from src.model import train_models, predict_price

st.set_page_config(page_title="PricePulse", page_icon="💹", layout="wide")
st.title("💹 PricePulse")
st.subheader("Adaptive Dynamic Pricing & Revenue Optimization")
st.write("Estimate a suggested retail price using product, competitor, demand, inventory and seasonal information.")

DATA_PATH = "data/retail_pricing_data.csv"

@st.cache_resource
def get_models():
    data = pd.read_csv(DATA_PATH)
    return data, train_models(data)

data, trained = get_models()
model, model_name, metrics, importance, comparison = trained

with st.sidebar:
    st.header("Product information")
    category = st.selectbox("Product category", ["Electronics", "Fashion", "Home", "Sports"])
    season = st.selectbox("Season", ["Winter", "Spring", "Summer", "Autumn"])
    base_price = st.number_input("Current/base price (₹)", min_value=1.0, value=999.0, step=50.0)
    competitor_price = st.number_input("Competitor price (₹)", min_value=1.0, value=949.0, step=50.0)
    inventory = st.number_input("Available inventory (units)", min_value=0, value=100, step=5)
    demand = st.number_input("Estimated demand (units)", min_value=0, value=180, step=5)
    discount_rate = st.slider("Current discount rate", 0.0, 0.5, 0.05, 0.01)

if st.button("Calculate suggested price", type="primary"):
    inputs = {
        "category": category, "season": season, "base_price": base_price,
        "competitor_price": competitor_price, "inventory": inventory,
        "demand": demand, "discount_rate": discount_rate
    }
    suggested = predict_price(model, inputs)
    current_revenue = base_price * min(demand, inventory)
    recommended_revenue = suggested * min(demand, inventory)
    st.session_state["result"] = {
        "suggested": suggested, "current_revenue": current_revenue,
        "recommended_revenue": recommended_revenue, "units": min(demand, inventory),
        "base_price": base_price
    }

if "result" in st.session_state:
    result = st.session_state["result"]
    st.header("Recommended pricing result")
    a,b,c = st.columns(3)
    a.metric("Suggested price", f"₹{result['suggested']:,.2f}")
    b.metric("Price change", f"{(result['suggested']/result['base_price']-1)*100:+.1f}%")
    c.metric("Units considered", f"{result['units']:,.0f}")
    st.subheader("Revenue comparison")
    d,e,f = st.columns(3)
    d.metric("Revenue at current price", f"₹{result['current_revenue']:,.2f}")
    e.metric("Revenue at recommended price", f"₹{result['recommended_revenue']:,.2f}")
    difference = result["recommended_revenue"] - result["current_revenue"]
    f.metric("Estimated revenue difference", f"₹{difference:,.2f}", delta=f"{(difference/max(result['current_revenue'],1))*100:+.1f}%")
    st.bar_chart(pd.DataFrame({
        "Revenue (₹)": [result["current_revenue"], result["recommended_revenue"]]
    }, index=["Current price", "Recommended price"]))
    st.caption("Revenue estimate assumes the same sellable unit count at both prices; it does not model price elasticity or guarantee sales.")

st.divider()
st.header("Demand and inventory analysis")
left,right=st.columns(2)
with left:
    st.metric("Average sample demand", f"{data['demand'].mean():,.0f} units")
    st.bar_chart(data.groupby("category")["demand"].mean())
with right:
    st.metric("Average sample inventory", f"{data['inventory'].mean():,.0f} units")
    st.bar_chart(data.groupby("category")["inventory"].mean())

st.divider()
st.header("Model performance")
x,y,z=st.columns(3)
x.metric("Selected model", model_name)
y.metric("Mean absolute error", f"₹{metrics['mae']:,.2f}")
z.metric("R² score", f"{metrics['r2']:.3f}")
st.subheader("Model comparison")
st.dataframe(comparison, use_container_width=True)
st.subheader("Feature importance")
st.bar_chart(importance.set_index("feature")["importance"])
st.info("The included 1,500-row dataset is synthetic demonstration data. Validate with real business data before making pricing decisions.")
