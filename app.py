import streamlit as st         
import joblib      
st.title("House Price Prediction")
st.markdown("###Enter the details of the house")
st.write("Enter the house details below to predict the price.")
model = joblib.load("house_price_model.pkl")
# Input fields for house features
lot_area=st.number_input("Lot Area (in square feet)", min_value=1000,max_value=50000,value=8000)
#add overall quality
overall_quality=st.slider("Overall Quality ",min_value=1,max_value=10,value =5)
#Garage Capacity
garage_cars=st.selectbox("Garage Capacity (Numberof Cars)", options=[0, 1, 2, 3, 4, 5], index=2)
#Add bedrooms
bedrooms=st.number_input("Number of Bedrooms",min_value=1,max_value=10,value=3)
#Add bathrooms
bathrooms=st.number_input("Number of Bathrooms",min_value=1.0,max_value=6.0,value=2.0,step=0.5)
#House Age
house_age=st.number_input("House Age (in years)",min_value=0,max_value=200,value=20)

#Create a predict button
st.sidebar.header("House Details")                      
lot_area = st.sidebar.number_input("Lot Area (in square feet)", min_value=1000, max_value=50000, value=8000)
if st.button("Predict Price"):
    st.write("Predict button clicked!")
    input_data = [[
          lot_area,
          overall_quality,
          garage_cars,
          bedrooms,
          bathrooms,
          house_age
    ]]

    prediction = model.predict(input_data)
    st.success(f"Predicted House Price: ${prediction[0]:,.2f}")
    st.subheader("House Details")
    st.write("Lot Area:", lot_area)
    st.write("Garage:", garage_cars)
    st.write("Bedrooms:", bedrooms)
    st.write("Bathrooms:", bathrooms)
    st.write("Quality:", overall_quality)
#st.balloons()

    st.image(
        "house.jpg.png",
        width=500
)
    st.toast("Prediction completed!")
    st.markdown("---")
    st.write("Built using")
    st.write("- Python")
    st.write("- Pandas")
    st.write("- Scikit-learn")
    st.write("- Streamlit")

