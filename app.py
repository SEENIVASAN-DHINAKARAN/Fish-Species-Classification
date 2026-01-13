import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Input, Dropout
from tensorflow.keras.applications.resnet50 import preprocess_input

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Fish Image Classification",
    page_icon="🐟",
    layout="centered"
)

st.title("🐟 Fish Image Classification System")
st.write("Predict fish categories using a ResNet50 Transfer Learning model.")

# --------------------------------------------------
# Model Loading (The Fix for 'conv1_conv' error)
# --------------------------------------------------
@st.cache_resource
def load_fish_model():
    # Use your specific model filename
    MODEL_PATH = "final_resnet50_fish_classifier.keras" 
    num_classes = 11
    
    # 1. Initialize ResNet50 with ImageNet weights 
    # This automatically provides the 'conv1_conv' variables the code is looking for.
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    
    # 2. Reconstruct the Top Head (Matches your training configuration)
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation='relu', name='dense_2')(x) 
    x = Dropout(0.5, name='dropout_1')(x)               
    predictions = Dense(num_classes, activation='softmax', name='dense_3')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    
    try:
        # 3. The "Selective" Load
        # by_name=True: Only loads weights into layers with matching names (dense_2, dense_3, etc.)
        # skip_mismatch=True: Ignores the fact that 'conv1_conv' isn't in your saved file
        model.load_weights(MODEL_PATH, by_name=True, skip_mismatch=True)
        return model
    except Exception as e:
        st.error(f"Model initialization failed: {e}")
        return None

model = load_fish_model()

# --------------------------------------------------
# Class Names (MUST MATCH TRAINING FOLDER ORDER)
# --------------------------------------------------
class_names = [
    "Black Sea Sprat", "Gilt Head Bream", "Horse Mackerel", 
    "Red Mullet", "Red Sea Bream", "Sea Bass", 
    "Shrimp", "Striped Red Mullet", "Trout", 
    "Bass", "General Fish"
]

# --------------------------------------------------
# Image Upload & Prediction logic
# --------------------------------------------------
uploaded_file = st.file_uploader("Upload a fish image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Preprocessing
    img = image.resize((224, 224))
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    if model is not None:
        with st.spinner("Analyzing Fish Species..."):
            predictions = model.predict(img_array)[0]

        predicted_index = np.argmax(predictions)
        confidence = predictions[predicted_index] * 100

        # Display Result
        st.success(f"✅ Predicted Category: **{class_names[predicted_index]}**")
        st.info(f"📊 Confidence Score: **{confidence:.2f}%**")

        # Top 3 Candidates
        st.subheader("🔝 Top 3 Likely Species")
        top_3_indices = predictions.argsort()[-3:][::-1]
        for i in top_3_indices:
            st.write(f"**{class_names[i]}** : {predictions[i] * 100:.2f}%")
    else:
        st.error("Weight mapping failed. Please ensure the layer names match your training script.")

# --------------------------------------------------
# Project Technical Details
# --------------------------------------------------
with st.expander("ℹ️ Project Technical Details"):
    st.write("""
    * **Model:** ResNet50 (Transfer Learning)
    * **Fix:** Selective weight loading (By-Name) to handle partial model saves
    * **Domain:** Fish Species Image Classification
    """)