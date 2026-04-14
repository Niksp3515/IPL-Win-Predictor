import pandas as pd
import streamlit as st
import pickle

st.set_page_config(page_title="IPL Winner Predictor", page_icon="🏏", layout="wide")


st.markdown("""
<style>
    /* Global Styling */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 900px;
    }
    
    /* Header Styling */
    h1 {
        color: #2e3b4e;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        text-align: center;
        font-weight: 800;
        margin-bottom: 30px;
    }
    
    /* Elegant Metric Cards */
    [data-testid="stMetricValue"] {
        font-size: 3rem !important;
        font-weight: 700;
        color: #4a90e2;
    }
    
    /* Button Styling with Gradient */
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        color: white;
        border: none;
        padding: 15px 32px;
        text-align: center;
        font-size: 18px;
        font-weight: bold;
        border-radius: 50px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        background: linear-gradient(135deg, #2a5298 0%, #1e3c72 100%);
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0, 0, 0, 0.15);
        color: white;
    }
    
    /* Streamlit expander and containers */
    .st-emotion-cache-1y4p8pa {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 15px;
        padding: 20px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05);
    }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 style='text-align: center;'>🏏 IPL Match Win Predictor</h1>", unsafe_allow_html=True)


try:
    with open('pipe.pkl', 'rb') as f:
        pipe = pickle.load(f)
except FileNotFoundError:
    st.error("Model file 'pipe.pkl' not found.")
    st.stop()

# Data Lists
teams = ['Sunrisers Hyderabad', 'Mumbai Indians', 'Royal Challengers Bangalore', 
         'Kolkata Knight Riders', 'Kings XI Punjab', 'Chennai Super Kings', 
         'Rajasthan Royals', 'Delhi Capitals']

cities = ['Hyderabad', 'Mumbai', 'Indore', 'Kolkata', 'Bangalore', 'Delhi',
       'Chandigarh', 'Jaipur', 'Chennai', 'Cape Town', 'Port Elizabeth',
       'Durban', 'Centurion', 'East London', 'Johannesburg', 'Kimberley',
       'Bloemfontein', 'Cuttack', 'Ahmedabad', 'Nagpur', 'Dharamsala',
       'Visakhapatnam', 'Ranchi', 'Abu Dhabi', 'Sharjah',  'Pune',
       'Raipur', 'Mohali', 'Bengaluru']

# Input Section 1: Teams & Venue
st.write("### 🏟️ Match Setup")
col1, col2 = st.columns(2)
with col1:
    batting_team = st.selectbox('🏏 Select Batting Team', sorted(teams))
with col2:
    bowling_team = st.selectbox('🥎 Select Bowling Team', sorted(teams))

selected_city = st.selectbox('🌆 Select City', sorted(cities))

st.write("---")

# Input Section 2: Match Situation
st.write("### 📊 Match Progress (Second Innings)")

target = st.number_input('🎯 Target Score', min_value=1, step=1, value=150)

col3, col4, col5 = st.columns(3)
with col3:
    score = st.number_input('Current Score', min_value=0, max_value=target, step=1)
with col4:
    overs = st.number_input('Overs Completed', min_value=0.0, max_value=20.0, step=0.1)
with col5:
    wickets = st.number_input('Wickets Down', min_value=0, max_value=10, step=1)

st.write("---")

# Prediction Trigger
if st.button('Predict Probability'):
    if overs == 0:
        st.error("Overs completed cannot be zero. Please enter a valid number of overs.")
    elif score > target:
         st.error("Score cannot be greater than target.")
    else:
        runs_left = target - score
        balls_left = 120 - (int(overs) * 6 + (overs * 10 % 10)) 
        balls_left = 120 - (overs * 6)
        
        wickets_left = 10 - wickets
        
        crr = score / overs if overs > 0 else 0
        rrr = (runs_left * 6) / balls_left if balls_left > 0 else 0

        input_df = pd.DataFrame({'batting_team':[batting_team], 'bowling_team':[bowling_team],
                          'city':[selected_city], 'runs_left':[runs_left],
                          'balls_left':[balls_left], 'wickets':[wickets_left], 'total_runs_x':[target],
                          'crr':[crr], 'rrr':[rrr]})
        
        # Predict
        result = pipe.predict_proba(input_df)
        loss = result[0][0]
        win = result[0][1]
        
        win_pct = round(win * 100)
        loss_pct = round(loss * 100)
        
        # Display Results
        st.markdown("<h3 style='text-align: center; color: #666; margin-top: 30px;'>Live Win Probability</h3>", unsafe_allow_html=True)
        
        res_col1, res_col2 = st.columns(2)
        
        with res_col1:
            st.metric(label=f"{batting_team}", value=f"{win_pct}%")
            st.progress(win)
            
        with res_col2:
            st.metric(label=f"{bowling_team}", value=f"{loss_pct}%")
            st.progress(loss)
