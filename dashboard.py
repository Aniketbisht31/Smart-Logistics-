import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import requests
import json
from datetime import datetime, timedelta

st.set_page_config(page_title="Smart Logistics Dashboard", layout="wide")

st.title("🚚 Smart Logistics Optimization System")
st.markdown("### Real-time Forecasting & Route Optimization")

# Sidebar for controls
st.sidebar.header("Control Panel")
prediction_type = st.sidebar.selectbox("Prediction Type", ["Traffic", "Sales"])
current_stock = st.sidebar.number_input("Current Inventory Level", value=150)

# Mock some data for visualization
def get_historical_data(p_type):
    if p_type == "Traffic":
        df = pd.read_csv('data/raw/traffic_data.csv').tail(100)
        return df, 'timestamp', 'congestion_level'
    else:
        df = pd.read_csv('data/raw/sales_data.csv').tail(30)
        return df, 'date', 'sales_volume'

df, time_col, val_col = get_historical_data(prediction_type)

# Layout
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader(f"Historical {prediction_type} Trends")
    fig = px.line(df, x=time_col, y=val_col, template="plotly_dark", color_discrete_sequence=['#00f2ff'])
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("System Insights")
    if st.button("Generate AI Optimization"):
        # In a real scenario, we'd call the API here
        # For the dashboard demo, we'll simulate the response based on the latest data
        latest_val = df[val_col].iloc[-1]
        
        if prediction_type == "Traffic":
            status = "CONGESTED" if latest_val > 0.6 else "CLEAR"
            insight = "Traffic is predicted to be heavy. Delay shipment by 2 hours." if status == "CONGESTED" else "Optimal time for delivery."
            score = 0.88
        else:
            status = "RESTOCK" if latest_val > current_stock else "STABLE"
            insight = f"Demand spike predicted. Increase stock by {round(latest_val * 1.2 - current_stock, 2)} units." if status == "RESTOCK" else "Stock levels sufficient."
            score = 0.94
            
        st.metric("Optimization Score", f"{score*100}%", delta="2.3%")
        st.info(f"**Status:** {status}")
        st.success(f"**Recommendation:** {insight}")

# Multi-city Simulation (Bonus)
st.divider()
st.subheader("🌐 Multi-City Logistics Network")
cities = ["New York", "Chicago", "Los Angeles", "Houston", "Phoenix"]
city_data = pd.DataFrame({
    'City': cities,
    'Congestion': np.random.uniform(0.2, 0.9, 5),
    'Demand': np.random.randint(50, 200, 5)
})

fig_city = px.bar(city_data, x='City', y='Congestion', color='Congestion', 
                 color_continuous_scale='RdYlGn_r', title="Real-time City Congestion Levels")
st.plotly_chart(fig_city, use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.write("Built by Antigravity AI")
