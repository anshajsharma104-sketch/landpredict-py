# landpredict.py
# A simple project that builds a prediction model for land value
# using synthetic data and serves a Streamlit interface.
# To run use: streamlit run landpredict.py
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score
import streamlit as st


DATA_FILE = "land_data.csv"


def create_dataset(path=DATA_FILE, overwrite=False):
    """Create a synthetic dataset and save to CSV.

    Fields:
      - location: City / Village / Posh Area
      - road_available: Yes / No
      - tourist_nearby: Yes / No
      - water_supply: Yes / No (municipal water)
      - school_nearby: Yes / No
      - hospital_nearby: Yes / No
      - market_nearby: Yes / No
      - soil_quality: Good / Average / Poor
      - area_sqft: numeric
      - price: target variable (in INR)
    
    Price Modifiers:
    - City: ₹8k-15k per sqft | Village: ₹2k-8k | Posh: ₹20k-40k
    - Road: +15% | Tourist: +25% | Water: +10% | School: +15%
    - Hospital: +12% | Market: +10% | Good Soil: +8%
    """
    if os.path.exists(path) and not overwrite:
        return pd.read_csv(path)

    rng = np.random.default_rng(42)
    n = 200
    
    locations = rng.choice(["City", "Village", "Posh Area"], size=n)
    road = rng.choice(["Yes", "No"], size=n)
    tourist = rng.choice(["Yes", "No"], size=n)
    water = rng.choice(["Yes", "No"], size=n)
    school = rng.choice(["Yes", "No"], size=n)
    hospital = rng.choice(["Yes", "No"], size=n)
    market = rng.choice(["Yes", "No"], size=n)
    soil_quality = rng.choice(["Good", "Average", "Poor"], size=n)
    
    area = rng.normal(5000, 1500, size=n).clip(500, None)

    # Base price per sqft by location
    base_price_per_sqft = np.select(
        [locations == "City", locations == "Village", locations == "Posh Area"],
        [
            rng.normal(10000, 2000, size=n).clip(8000, 15000),
            rng.normal(4000, 1500, size=n).clip(2000, 8000),
            rng.normal(28000, 5000, size=n).clip(20000, 40000)
        ]
    )
    
    price = base_price_per_sqft * area
    
    # Apply multipliers for different factors
    price = price * (1 + (road == "Yes") * 0.15)
    price = price * (1 + (tourist == "Yes") * 0.25)
    price = price * (1 + (water == "Yes") * 0.10)
    price = price * (1 + (school == "Yes") * 0.15)
    price = price * (1 + (hospital == "Yes") * 0.12)
    price = price * (1 + (market == "Yes") * 0.10)
    price = price * (1 + (soil_quality == "Good") * 0.08)
    
    # Add market fluctuation
    price += rng.normal(0, price * 0.05)
    
    # ensure no negative or tiny prices: clamp at base_rate * area
    min_price = base_price_per_sqft * area
    price = np.maximum(price, min_price)

    df = pd.DataFrame({
        "location": locations,
        "road_available": road,
        "tourist_nearby": tourist,
        "water_supply": water,
        "school_nearby": school,
        "hospital_nearby": hospital,
        "market_nearby": market,
        "soil_quality": soil_quality,
        "area_sqft": area,
        "price": price,
    })
    df.to_csv(path, index=False)
    return df


def train_models(df):
    # convert all categorical variables to numerical
    df_encoded = pd.get_dummies(df, columns=["location", "road_available", "tourist_nearby", 
                                              "water_supply", "school_nearby", "hospital_nearby",
                                              "market_nearby", "soil_quality"], drop_first=True)
    X = df_encoded.drop("price", axis=1)
    y = df_encoded["price"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

    lr = LinearRegression().fit(X_train, y_train)
    dt = DecisionTreeRegressor(max_depth=5, random_state=42).fit(X_train, y_train)

    models = {"LinearRegression": lr, "DecisionTree": dt}

    # evaluate
    results = {}
    for name, model in models.items():
        preds = model.predict(X_test)
        results[name] = {
            "mse": mean_squared_error(y_test, preds),
            "r2": r2_score(y_test, preds),
        }
    return models, results, X_train.columns


def main():
    st.set_page_config(page_title="Land Value Prediction", layout="wide")
    
    # Custom CSS for better styling - Vibrant Color Combo
    st.markdown("""
    <style>
    .main-header {
        text-align: center;
        background: linear-gradient(135deg, #FF6B6B 0%, #FF8E53 50%, #FE6B8B 100%);
        padding: 40px;
        border-radius: 15px;
        color: white;
        box-shadow: 0 8px 25px rgba(255, 107, 107, 0.4);
    }
    .main-header h1 {
        font-size: 2.5em;
        margin: 10px 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: bold;
        padding: 15px;
        border-radius: 8px;
        border: none;
        transition: all 0.4s cubic-bezier(0.25, 0.45, 0.45, 0.95);
        box-shadow: 0 2px 8px rgba(102, 126, 234, 0.3);
    }
    .stButton>button:hover {
        background: linear-gradient(135deg, #764ba2 0%, #FF6B6B 100%);
        transform: translateY(-3px);
        box-shadow: 0 12px 25px rgba(102, 126, 234, 0.6);
    }
    .stButton>button:active {
        transform: translateY(-1px);
    }
    </style>
    """, unsafe_allow_html=True)
    
    st.markdown("<div class='main-header'><h1>🏡 Land Value Prediction System</h1><p>🔥 Advanced AI Model with 9 Property Features | Indian Market Rates</p><p style='font-size: 0.9em;'>Predict land prices considering location, road, water, schools, hospitals, markets & soil quality</p></div>", unsafe_allow_html=True)
    
    df = create_dataset()
    models, results, feature_columns = train_models(df)
    
    # Sidebar
    st.sidebar.markdown("---")
    st.sidebar.markdown("## 📊 Data & Models")
    
    if st.sidebar.checkbox("📋 Show raw dataset"):
        st.sidebar.write("Total records:", len(df))
        st.dataframe(df, use_container_width=True)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### ⚙️ Prediction Method")
    
    method_name = st.sidebar.radio(
        "Choose prediction method:",
        options=["Trend Tracker (Linear)", "Rule-Based Prediction (Decision Tree)"],
        help="Trend Tracker learns linear patterns. Rule-Based uses decision rules."
    )
    
    model_key = "LinearRegression" if "Linear" in method_name else "DecisionTree"
    model = models[model_key]
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📍 Land Details & Features")
    
    col1, col2 = st.sidebar.columns(2)
    with col1:
        st.markdown("**Location:**")
    with col2:
        loc_display = st.selectbox(
            "Select location type",
            ["🏙️ City","🌾 Village","🏘️ Posh Area"],
            key="loc_select",
            label_visibility="collapsed"
        )
    # map back to plain category
    loc = {
        "🏙️ City": "City",
        "🌾 Village": "Village",
        "🏘️ Posh Area": "Posh Area"
    }[loc_display]
    st.sidebar.write("")  # spacing between fields
    
    col1, col2 = st.sidebar.columns(2)
    with col1:
        st.markdown("**Road Access:**")
    with col2:
        road_display = st.selectbox(
            "Select road status",
            ["🟢 Yes","🔴 No"],
            key="road_select",
            label_visibility="collapsed"
        )
    road_opt = "Yes" if "Yes" in road_display else "No"
    st.sidebar.write("")
    
    col1, col2 = st.sidebar.columns(2)
    with col1:
        st.markdown("**Tourist Places:**")
    with col2:
        tourist_display = st.selectbox(
            "Select tourist status",
            ["🎯 Yes","🚫 No"],
            key="tourist_select",
            label_visibility="collapsed"
        )
    tourist_opt = "Yes" if "Yes" in tourist_display else "No"
    st.sidebar.write("")
    
    col1, col2 = st.sidebar.columns(2)
    with col1:
        st.markdown("**Water Supply:**")
    with col2:
        water_display = st.selectbox(
            "Select water status",
            ["💧 Yes","🚱 No"],
            key="water_select",
            label_visibility="collapsed"
        )
    water_opt = "Yes" if "Yes" in water_display else "No"
    st.sidebar.write("")
    
    col1, col2 = st.sidebar.columns(2)
    with col1:
        st.markdown("**School Nearby:**")
    with col2:
        school_display = st.selectbox(
            "Select school status",
            ["🎒 Yes","🚫 No"],
            key="school_select",
            label_visibility="collapsed"
        )
    school_opt = "Yes" if "Yes" in school_display else "No"
    st.sidebar.write("")
    
    col1, col2 = st.sidebar.columns(2)
    with col1:
        st.markdown("**Hospital Nearby:**")
    with col2:
        hospital_display = st.selectbox(
            "Select hospital status",
            ["🏥 Yes","🚫 No"],
            key="hospital_select",
            label_visibility="collapsed"
        )
    hospital_opt = "Yes" if "Yes" in hospital_display else "No"
    st.sidebar.write("")
    
    col1, col2 = st.sidebar.columns(2)
    with col1:
        st.markdown("**Market/Shop:**")
    with col2:
        market_display = st.selectbox(
            "Select market status",
            ["🛒 Yes","🚫 No"],
            key="market_select",
            label_visibility="collapsed"
        )
    market_opt = "Yes" if "Yes" in market_display else "No"
    st.sidebar.write("")
    
    col1, col2 = st.sidebar.columns(2)
    with col1:
        st.markdown("**Soil Quality:**")
    with col2:
        soil_display = st.selectbox(
            "Select soil quality",
            ["🌱 Good","🟡 Average","🟤 Poor"],
            key="soil_select",
            label_visibility="collapsed"
        )
    soil_opt = soil_display.split()[1]  # second word is Good/Average/Poor
    st.sidebar.write("")
    
    st.sidebar.markdown("**Land Area (sqft):**")
    area = st.sidebar.slider("Area in square feet", min_value=500.0, max_value=15000.0, value=5000.0, step=100.0)
    
    st.sidebar.markdown("---")
    
    # Prediction button
    if st.sidebar.button("🎯 PREDICT LAND VALUE", use_container_width=True):
        # Create input dataframe with all features
        input_df = pd.DataFrame({
            "location": [loc],
            "road_available": [road_opt],
            "tourist_nearby": [tourist_opt],
            "water_supply": [water_opt],
            "school_nearby": [school_opt],
            "hospital_nearby": [hospital_opt],
            "market_nearby": [market_opt],
            "soil_quality": [soil_opt],
            "area_sqft": [area],
        })
        
        # Encode categorical variables to match training data
        input_encoded = pd.get_dummies(input_df, columns=["location", "road_available", "tourist_nearby", 
                                                           "water_supply", "school_nearby", "hospital_nearby",
                                                           "market_nearby", "soil_quality"], drop_first=True)
        
        # Get training data columns
        df_encoded = pd.get_dummies(
            create_dataset(), 
            columns=["location", "road_available", "tourist_nearby", "water_supply", 
                    "school_nearby", "hospital_nearby", "market_nearby", "soil_quality"], 
            drop_first=True
        )
        
        # Add missing columns with 0
        for col in df_encoded.drop("price", axis=1).columns:
            if col not in input_encoded.columns:
                input_encoded[col] = 0
        
        # Reorder to match training columns
        input_encoded = input_encoded[df_encoded.drop("price", axis=1).columns]
        
        pred = model.predict(input_encoded)[0]
        # calculate a baseline from input features to avoid tiny predictions
        # compute a deterministic baseline price using mid-rates
        base_rates = {"City":11000, "Village":5000, "Posh Area":30000}
        rate = base_rates.get(loc, 5000)
        baseline = rate * area
        baseline *= (1 + (road_opt=="Yes")*0.15)
        baseline *= (1 + (tourist_opt=="Yes")*0.25)
        baseline *= (1 + (water_opt=="Yes")*0.10)
        baseline *= (1 + (school_opt=="Yes")*0.15)
        baseline *= (1 + (hospital_opt=="Yes")*0.12)
        baseline *= (1 + (market_opt=="Yes")*0.10)
        if soil_opt == "Good":
            baseline *= 1.08
        # final prediction cannot be below baseline
        pred = max(pred, baseline, 1)
        
        # Display prediction with enhanced vibrant styling
        st.markdown("---")
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 30px; border-radius: 15px; text-align: center; border: 3px solid #FF6B6B; box-shadow: 0 8px 25px rgba(102, 126, 234, 0.3);">
                <h2 style="color: #FFD93D; margin: 0; text-shadow: 1px 1px 2px rgba(0,0,0,0.3);">💰 Predicted Land Value</h2>
                <h1 style="color: #FF6B6B; margin: 15px 0; font-size: 2.5em;">₹: {pred:,.0f}</h1>
                <p style="color: #E8F5E9; margin: 5px 0;"><strong>Method:</strong> {method_name}</p>
                <p style="color: #E8F5E9; margin: 5px 0;"><strong>Location:</strong> {loc} | <strong>Area:</strong> {area:,.0f} sqft</p>
                <p style="color: #E8F5E9; margin: 5px 0;"><strong>Features:</strong> Road: {road_opt} | Tourist: {tourist_opt} | Water: {water_opt}</p>
                <p style="color: #E8F5E9; margin: 5px 0;">School: {school_opt} | Hospital: {hospital_opt} | Market: {market_opt} | Soil: {soil_opt}</p>
            </div>
            """, unsafe_allow_html=True)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📈 Model Performance")
    
    st.sidebar.markdown("**What are these metrics?**")
    with st.sidebar.expander("📊 R² Score (Coefficient of Determination)"):
        st.markdown("""
        - **Range:** 0 to 1 (higher is better)
        - **Meaning:** How well the model explains the variation in land prices
        - **Example:**
          - R² = 0.95 means the model explains 95% of price variations
          - R² = 0.50 means the model explains only 50% of variations
        - **Interpretation:** Closer to 1.0 = better predictions
        """)
    
    with st.sidebar.expander("📉 Mean Squared Error (MSE)"):
        st.markdown("""
        - **Range:** 0 to ∞ (lower is better)
        - **Meaning:** Average squared difference between predicted and actual prices
        - **Example:**
          - MSE = 1,00,00,000 means average prediction error is ~₹1 Crore
          - MSE = 10,00,00,000 means average error is ~₹10 Crore
        - **Interpretation:** Closer to 0 = more accurate predictions
        """)
    
    st.sidebar.markdown("---")
    perf_tab1, perf_tab2 = st.sidebar.tabs(["Trend Tracker", "Rule-Based"])
    
    with perf_tab1:
        lr_results = results["LinearRegression"]
        st.metric("R² Score", f"{lr_results['r2']:.4f}")
        st.metric("Mean Squared Error (INR)", f"₹{lr_results['mse']:,.0f}")
    
    with perf_tab2:
        dt_results = results["DecisionTree"]
        st.metric("R² Score", f"{dt_results['r2']:.4f}")
        st.metric("Mean Squared Error (INR)", f"₹{dt_results['mse']:,.0f}")
    
    # Main content area
    st.markdown("---")
    st.markdown("## 📚 About the Prediction System")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 🔍 Trend Tracker (Linear Regression)
        - Identifies **linear patterns** in land values
        - Best for understanding **direct relationships**
        - Fast prediction with clear learnable trends
        """)
    
    with col2:
        st.markdown("""
        ### 🌳 Rule-Based Prediction (Decision Tree)
        - Applies **decision rules** based on features
        - Captures **non-linear patterns**
        - Easy to interpret: "if X then Y"
        """)
    
    st.markdown("---")
    st.markdown("## 🎯 Key Features Considered in Valuation")
    
    feat_col1, feat_col2, feat_col3 = st.columns(3)
    
    with feat_col1:
        st.markdown("""
        #### 🏠 Location Type
        - **City:** ₹8k-15k/sqft
        - **Village:** ₹2k-8k/sqft  
        - **Posh Area:** ₹20k-40k/sqft
        """)
    
    with feat_col2:
        st.markdown("""
        #### 🛣️ Infrastructure
        - **Road Access:** +15%
        - **Water Supply:** +10%
        - **Market/Shop:** +10%
        """)
    
    with feat_col3:
        st.markdown("""
        #### 🏥 Amenities
        - **Schools Nearby:** +15%
        - **Hospital Nearby:** +12%
        - **Tourist Places:** +25%
        - **Soil Quality:** +8%
        """)


if __name__ == "__main__":
    main()
