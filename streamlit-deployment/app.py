import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical
import numpy as np
import os
from PIL import Image
import pandas as pd

st.set_page_config(page_title="CIFAR-10 CNN Classifier", layout="centered")

st.title("🖼️ CIFAR-10 Image Classifier")
st.write("Upload an image to classify it into one of 10 categories!")

# Class names
class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
               'dog', 'frog', 'horse', 'ship', 'truck']

@st.cache_resource
def load_trained_model():
    model_path = 'models/cnn_model.h5'
    if os.path.exists(model_path):
        return load_model(model_path)
    else:
        st.error("Model not found! Please train the model first.")
        return None

model = load_trained_model()

# File uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None and model is not None:
    # Display image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)
    
    # Preprocess
    image = image.resize((32, 32))
    image = image.convert('RGB')
    img_array = np.array(image) / 255.0
    img_array = img_array.reshape(1, 32, 32, 3)
    
    # Predict
    with st.spinner("Classifying..."):
        predictions = model.predict(img_array, verbose=0)
        predicted_class = np.argmax(predictions[0])
        confidence = np.max(predictions[0]) * 100
    
    # Show result
    st.success(f"**Prediction:** {class_names[predicted_class]}")
    st.info(f"**Confidence:** {confidence:.2f}%")
    
    # Show all probabilities
    st.subheader("All Class Probabilities")
    prob_df = pd.DataFrame({
        'Class': class_names,
        'Probability (%)': predictions[0] * 100
    }).sort_values('Probability (%)', ascending=False)
    
    st.bar_chart(prob_df.set_index('Class'))

elif uploaded_file is not None and model is None:
    st.warning("Model not loaded. Cannot make predictions.")

# Sidebar info
with st.sidebar:
    st.header("About")
    st.write("""
    This is a simple CNN trained on CIFAR-10 dataset.
    
    **Classes:** airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck
    
    **Model:** 3 Conv layers + Dense layers
    """)
    
    if st.button("Test on CIFAR-10 Test Set"):
        if model:
            (_, _), (x_test, y_test) = cifar10.load_data()
            x_test = x_test.astype('float32') / 255.0
            y_test = to_categorical(y_test, 10)
            
            loss, acc = model.evaluate(x_test, y_test, verbose=0)
            st.metric("Test Accuracy", f"{acc*100:.2f}%")
        else:
            st.error("Model not loaded!")

# Need to import PIL and pandas
# from PIL import Image
# import pandas as pd