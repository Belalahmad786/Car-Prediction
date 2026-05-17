import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Page Title  
st.title("Car Price prediction App")

st.write("Prediction car price using Linear Regression")

# Load dataset 
df=pd.read_csv("C:\\Users\\NEHAL AHMAD\\Downloads\\ML data set\\CarPrice_Assignment.csv")

# Feature and Target 
X=df[["enginesize","horsepower","curbweight","carwidth"]]
y=df["price"]

# train Test Split 
X_train,X_test,y_train,y_test=train_test_split(
    X,y,test_size=0.2,random_state=42
)

# Train the model 
model =LinearRegression()
model.fit(X_train,y_train)

# Sidebar Inputs 
st.sidebar.header("Enter car Feature")
engine_size=st.sidebar.slider(
    "Engine_size",int(df["enginesize"].min()),
    int(df["enginesize"].max()),120
)

horsepower=st.sidebar.slider(
    "horsepower",int(df["horsepower"].min()),
    int(df["horsepower"].max()),100
)

curbweight=st.sidebar.slider(
    "curb weight",int(df["curbweight"].min()),
    int(df["curbweight"].max()),100
)

carwidth = st.sidebar.slider(
    "Car Width",
    float(df["carwidth"].min()),
    float(df["carwidth"].max()),
    65.0
)

# Input data 
input_data = pd.DataFrame({
    'enginesize': [engine_size],
    'horsepower': [horsepower],
    'curbweight': [curbweight],
    'carwidth': [carwidth]
})

# Prediction
prediction = model.predict(input_data)

# Output
st.subheader("Predicted Car Price 💰")

st.success(f"${prediction[0]:,.2f}")

# Show Dataset
if st.checkbox("Show Dataset"):
    st.write(df.head())

# Model Score
score = model.score(X_test, y_test)

st.subheader("Model Accuracy")

st.info(f"R² Score: {score:.2f}")

st.success(f"Predicted Price: ${prediction[0]:,.2f}")

import matplotlib.pyplot as plt

# Prediction for Graph
y_pred = model.predict(X_test)

# Create Figure
fig, ax = plt.subplots(figsize=(7,5))

# Scatter Plot
ax.scatter(y_test, y_pred)

# Best Fit Line
ax.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
)

# Labels
ax.set_xlabel("Actual Price")
ax.set_ylabel("Predicted Price")
ax.set_title("Actual vs Predicted")

# Show in Streamlit
st.pyplot(fig)

