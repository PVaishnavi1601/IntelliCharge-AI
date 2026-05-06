import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import DBSCAN
import pydeck as pdk

# --- Page Config ---
st.set_page_config(page_title="IntelliCharge AI", layout="wide")

st.title("⚡ IntelliCharge AI: BESCOM Decision Support Dashboard")
st.write("Comprehensive Decision-Support Layer for Grid-Aware EV Infrastructure Planning.")

# --- Fixed Bengaluru Zone Coordinates ---
ZONE_COORDS = {
    'Whitefield': {'lat': 12.9698, 'lon': 77.7500},
    'Electronic City': {'lat': 12.8468, 'lon': 77.6687},
    'Indiranagar': {'lat': 12.9784, 'lon': 77.6408},
    'Jayanagar': {'lat': 12.9304, 'lon': 77.5838},
    'Marathahalli': {'lat': 12.9569, 'lon': 77.7011},
    'Koramangala': {'lat': 12.9352, 'lon': 77.6245},
    'HSR Layout': {'lat': 12.9121, 'lon': 77.6446},
    'Malleshwaram': {'lat': 13.0034, 'lon': 77.5706},
    'Yelahanka': {'lat': 13.1007, 'lon': 77.5963},
    'Banashankari': {'lat': 12.9271, 'lon': 77.5548}
}

# --- Load Data ---
@st.cache_data
def load_data():
    np.random.seed(42)
    n_samples = 200
    zones = list(ZONE_COORDS.keys())

    data = {
        'Zone': np.random.choice(zones, n_samples),
        'Hour': np.random.randint(0, 24, n_samples),
        'Temperature': np.random.uniform(22, 35, n_samples),
        'Traffic_Density': np.random.randint(50, 500, n_samples),
        'Current_Load_KVA': np.random.uniform(150, 450, n_samples),
        'Base_Demand_KVA': np.random.uniform(100, 300, n_samples),
        'EV_Arrivals': np.random.randint(0, 20, n_samples),
        'Solar_Generation_KVA': np.random.uniform(0, 150, n_samples),
    }

    df = pd.DataFrame(data)

    # Assign geo coordinates per zone
    df['Latitude'] = df['Zone'].apply(lambda z: ZONE_COORDS[z]['lat'] + np.random.uniform(-0.005, 0.005))
    df['Longitude'] = df['Zone'].apply(lambda z: ZONE_COORDS[z]['lon'] + np.random.uniform(-0.005, 0.005))

    # Target demand
    df['Target_Demand_KVA'] = (
        df['EV_Arrivals'] * np.random.uniform(5, 10, n_samples)
        + df['Base_Demand_KVA']
        - df['Solar_Generation_KVA'] * 0.3
    )

    return df

df = load_data()

# --- Sidebar ---
st.sidebar.header("Planner Controls")
selected_zone = st.sidebar.selectbox("Select Zone", df['Zone'].unique())
selected_hour = st.sidebar.slider("Select Hour of Day", 0, 23, 19)
selected_load = st.sidebar.slider("Transformer Current Load (KVA)", 150, 450, 320)
pricing_scheme = st.sidebar.selectbox("Tariff Scheme", ["Standard Flat Tariff", "Time-of-Use (ToU)"])

# Highlight selected zone name in bold
st.markdown(f"### Selected Zone: **{selected_zone}**")

# --- Demand Prediction ---
st.markdown("### Part A: Demand Prediction & Scheduling Optimization")

zone_filtered_data = df[df['Zone'] == selected_zone]

X = zone_filtered_data[['Hour', 'Temperature', 'Traffic_Density', 'Base_Demand_KVA', 'EV_Arrivals']]
y = zone_filtered_data['Target_Demand_KVA']

if len(X) > 5:
    model = RandomForestRegressor(n_estimators=50, random_state=42)
    model.fit(X, y)

    input_data = pd.DataFrame({
        'Hour': [selected_hour],
        'Temperature': [30],
        'Traffic_Density': [250],
        'Base_Demand_KVA': [200],
        'EV_Arrivals': [12]
    })

    predicted_demand = model.predict(input_data)[0]
else:
    predicted_demand = 250

# Optimization logic
threshold_limit = 300
if selected_load > threshold_limit and 18 <= selected_hour <= 21:
    optimized_demand = predicted_demand * 0.6
else:
    optimized_demand = predicted_demand

col1, col2 = st.columns(2)

with col1:
    st.metric("Predicted Charging Demand", f"{predicted_demand:.2f} KVA")

with col2:
    if 18 <= selected_hour <= 21 and selected_load > threshold_limit:
        st.error("⚠️ Peak Load Stress → Shift Charging")
    else:
        st.success("✅ Grid Stable")

# Load balancing
baseline = predicted_demand + 50
reduction = ((baseline - optimized_demand) / baseline) * 100

st.write(f"Baseline: **{baseline:.2f} KVA**")
st.write(f"Optimized: **{optimized_demand:.2f} KVA**")
st.info(f"Peak reduction: {reduction:.2f}%")

# Feature importance
if len(X) > 5:
    feat = pd.DataFrame({
        'Feature': X.columns,
        'Importance': model.feature_importances_
    }).sort_values(by='Importance', ascending=False)

    st.bar_chart(feat.set_index('Feature'))

# --- Infrastructure Planning ---
st.markdown("### Part B: Charging Infrastructure Location Planning")

high_demand_data = zone_filtered_data[zone_filtered_data['EV_Arrivals'] > 5]

zone_lat = ZONE_COORDS[selected_zone]['lat']
zone_lon = ZONE_COORDS[selected_zone]['lon']

zone_center = pd.DataFrame({
    'lat': [zone_lat],
    'lon': [zone_lon],
    'label': [f"{selected_zone} Center"]
})

if len(high_demand_data) >= 2:

    coords = high_demand_data[['Latitude', 'Longitude']].values
    db = DBSCAN(eps=0.01, min_samples=2).fit(coords)

    high_demand_data = high_demand_data.copy()
    high_demand_data['Cluster'] = db.labels_

    clusters = high_demand_data[high_demand_data['Cluster'] != -1]['Cluster'].unique()

    locations = []
    for c in clusters:
        subset = high_demand_data[high_demand_data['Cluster'] == c]
        locations.append({
            'lat': subset['Latitude'].mean(),
            'lon': subset['Longitude'].mean(),
            'Estimated Priority Score': len(subset) * 2.5,
            'label': 'EV Station'
        })

    loc_df = pd.DataFrame(locations)

    st.write(f"Recommended New Charging Station Locations in **{selected_zone}**:")
    st.dataframe(loc_df)

    # --- PyDeck Map ---
    st.pydeck_chart(pdk.Deck(
        map_style="light",
        initial_view_state=pdk.ViewState(
            latitude=zone_lat,
            longitude=zone_lon,
            zoom=14,
            pitch=40
        ),
        layers=[
            # 🌐 Zone Highlight
            pdk.Layer(
                "ScatterplotLayer",
                data=zone_center,
                get_position='[lon, lat]',
                get_radius=100,
                get_fill_color=[0, 102, 255, 80]
            ),

            # 🔵 Center Point
            pdk.Layer(
                "ScatterplotLayer",
                data=zone_center,
                get_position='[lon, lat]',
                get_radius=12,
                get_fill_color=[0, 0, 255, 255]
            ),

            # 🔴 EV Stations
            pdk.Layer(
                "ScatterplotLayer",
                data=loc_df,
                get_position='[lon, lat]',
                get_radius=15,
                get_fill_color=[255, 0, 0, 255]
            )
        ],
        tooltip={
            "html": "<b>{label}</b><br/>Priority: {Estimated Priority Score}",
            "style": {"backgroundColor": "black", "color": "white"}
        }
    ))

else:
    st.info(f"Not enough demand data in **{selected_zone}**")

    st.pydeck_chart(pdk.Deck(
        map_style="light",
        initial_view_state=pdk.ViewState(
            latitude=zone_lat,
            longitude=zone_lon,
            zoom=14
        ),
        layers=[
            pdk.Layer(
                "ScatterplotLayer",
                data=zone_center,
                get_position='[lon, lat]',
                get_radius=20,
                get_fill_color=[0, 0, 255, 255]
            )
        ]
    ))