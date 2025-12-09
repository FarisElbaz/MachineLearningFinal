import streamlit as st
import pandas as pd
import numpy as np
import time
from inference import predict, load_artifacts

# Set page configuration
st.set_page_config(
    page_title="Online Shopper Purchase Prediction",
    page_icon="🛍️",
    layout="wide"
)

# Title and description
st.title("🛍️ Online Shopper Purchase Prediction")
st.markdown("""
This application predicts whether a visitor to an online shop will make a purchase (Revenue) based on their browsing behavior.
""")

# Sidebar for inputs
st.sidebar.header("Visitor Session Data")

def user_input_features():
    # Numerical Inputs (Defaults based on dataset medians/means)
    with st.sidebar.expander("Browsing Metrics", expanded=True):
        admin = st.number_input("Administrative Pages (Avg: 2)", min_value=0, value=2)
        admin_dur = st.number_input("Administrative Duration (Avg: 80s)", min_value=0.0, value=75.0)
        info = st.number_input("Informational Pages (Avg: 0-1)", min_value=0, value=0)
        info_dur = st.number_input("Informational Duration (Avg: 34s)", min_value=0.0, value=0.0)
        prod = st.number_input("ProductRelated Pages (Avg: 31)", min_value=0, value=30)
        prod_dur = st.number_input("ProductRelated Duration (Avg: 1194s)", min_value=0.0, value=1200.0)
    
    with st.sidebar.expander("Engagement Metrics", expanded=True):
        bounce = st.slider("Bounce Rate (Avg: 0.02)", 0.0, 1.0, 0.02, 0.01, help="Percentage of visitors who enter the site and then leave rather than continuing to view other pages.")
        exit_rate = st.slider("Exit Rate (Avg: 0.04)", 0.0, 1.0, 0.04, 0.01, help="Percentage of page views that were the last in the session.")
        page_values = st.number_input("Page Values (Avg: 5.8)", min_value=0.0, value=0.0, help="Average value for a web page that a user visited before completing an e-commerce transaction.")
        special_day = st.slider("Special Day Closeness (0=Far, 1=On Day)", 0.0, 1.0, 0.0, 0.2)
    
    with st.sidebar.expander("Visitor Details", expanded=True):
        month = st.selectbox("Month", 
                             ['May', 'Nov', 'Mar', 'Dec', 'Oct', 'Sep', 'Aug', 'Jul', 'June', 'Feb']) # Ordered by frequency roughly
        visitor_type = st.selectbox("Visitor Type",
                                    ['Returning_Visitor', 'New_Visitor', 'Other'])
        weekend = st.checkbox("Weekend", value=False)
        
        # Technical details with descriptive labels
        # Mappings based on frequency analysis (Top 3 highlighted)
        os_map = {
            2: "OS Type 2 (Most Common)", 
            1: "OS Type 1 (Common)", 
            3: "OS Type 3 (Common)",
            4: "OS Type 4", 8: "OS Type 8", 6: "OS Type 6", 7: "OS Type 7", 5: "OS Type 5"
        }
        os = st.selectbox("Operating System", 
                          options=[2, 1, 3, 4, 8, 6, 7, 5], 
                          format_func=lambda x: os_map.get(x, f"OS Type {x}"))
        
        browser_map = {
            2: "Browser Type 2 (Most Common)", 
            1: "Browser Type 1 (Common)", 
            4: "Browser Type 4", 
            5: "Browser Type 5",
            6: "Browser Type 6", 10: "Browser Type 10", 8: "Browser Type 8", 3: "Browser Type 3",
            13: "Browser Type 13", 7: "Browser Type 7", 12: "Browser Type 12", 11: "Browser Type 11"
        }
        browser = st.selectbox("Browser", 
                               options=[2, 1, 4, 5, 6, 10, 8, 3, 13, 7, 12, 11],
                               format_func=lambda x: browser_map.get(x, f"Browser Type {x}"))
                               
        region_map = {
            1: "Region 1 (Top Region)", 
            3: "Region 3 (Common)", 
            4: "Region 4 (Common)",
            2: "Region 2", 6: "Region 6", 7: "Region 7", 9: "Region 9", 8: "Region 8", 5: "Region 5"
        }
        region = st.selectbox("Region", 
                              options=[1, 3, 4, 2, 6, 7, 9, 8, 5],
                              format_func=lambda x: region_map.get(x, f"Region {x}"))
                              
        traffic_map = {
            2: "Traffic Source 2 (Top Source)", 
            1: "Traffic Source 1 (Direct?)", 
            3: "Traffic Source 3 (Search?)",
            4: "Source 4", 13: "Source 13", 10: "Source 10", 6: "Source 6", 8: "Source 8", 
            5: "Source 5", 11: "Source 11", 20: "Source 20", 9: "Source 9", 7: "Source 7"
        }
        traffic = st.selectbox("Traffic Type", 
                               options=[2, 1, 3, 4, 13, 10, 6, 8, 5, 11, 20, 9, 7, 15, 19, 14, 18, 16, 12, 17],
                               format_func=lambda x: traffic_map.get(x, f"Source {x}"))

    data = {
        'Administrative': admin,
        'Administrative_Duration': admin_dur,
        'Informational': info,
        'Informational_Duration': info_dur,
        'ProductRelated': prod,
        'ProductRelated_Duration': prod_dur,
        'BounceRates': bounce,
        'ExitRates': exit_rate,
        'PageValues': page_values,
        'SpecialDay': special_day,
        'Month': month,
        'OperatingSystems': os,
        'Browser': browser,
        'Region': region,
        'TrafficType': traffic,
        'VisitorType': visitor_type,
        'Weekend': weekend
    }
    
    return pd.DataFrame([data])

# Main panel
col1, col2 = st.columns([1, 2])

with col1:
    st.info("Adjust the values in the sidebar to simulate a visitor session.")
    input_df = user_input_features()
    st.write("### Current Session Input")
    st.dataframe(input_df.T.astype(str), height=500)

with col2:
    st.subheader("Prediction Result")
    
    if st.button("Predict Purchase Intent", type="primary"):
        with st.spinner("Analyzing parameters..."):
            try:
                # Add a small delay for graphical effect
                time.sleep(0.5)
                
                # Run prediction
                preds, probs = predict(input_df)
                
                prediction = preds[0]
                probability = probs[0]
                
                if prediction == 1:
                    st.success("## 🟢 Likely to Buy!")
                    st.metric("Purchase Probability", f"{probability:.1%}")
                    st.balloons()
                else:
                    st.error("## 🔴 Unlikely to Buy")
                    st.metric("Purchase Probability", f"{probability:.1%}")
                
                # Feature Explanation (Optional simple logic display)
                st.markdown("---")
                st.write("### Key Factors")
                if input_df['PageValues'][0] > 0:
                    st.markdown("- **Page Values**: High page value indicates strong purchase intent.")
                if input_df['ExitRates'][0] > 0.5:
                    st.markdown("- **High Exit Rate**: User is leaving pages quickly, reducing buy chance.")
                if input_df['ProductRelated'][0] > 20:
                    st.markdown("- **High Engagement**: Many product pages viewed.")
                    
            except Exception as e:
                st.error(f"An error occurred during prediction: {e}")
                st.exception(e)

    # Footer
    st.markdown("---")
    st.markdown("*Model: XGBoost Classifier (Optimized)*")

