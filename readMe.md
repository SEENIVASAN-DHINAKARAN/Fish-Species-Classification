🐟 Fish Image Classification using Deep Learning
📌 Project Overview

This project focuses on classifying fish images into multiple categories using Deep Learning.
A ResNet50 transfer learning model was trained on a fish image dataset and deployed using a Streamlit web application for real-time predictions.

The project covers:

Image preprocessing and augmentation

Training and fine-tuning a deep learning model

Model evaluation and selection

Deployment of the trained model using Streamlit

🎯 Objectives

Build an accurate fish image classification model

Compare CNN and transfer learning approaches

Deploy the best-performing model for real-time inference

Provide a user-friendly web interface

🧠 Model Used

ResNet50 (Transfer Learning)

Pre-trained on ImageNet

Fine-tuned on fish dataset

Achieved high accuracy and strong generalization

🗂️ Dataset Structure

The dataset is organized into training, validation, and testing folders:

data/
│
├── train/
│   ├── class_1/
│   ├── class_2/
│   └── ...
│
├── val/
│   ├── class_1/
│   ├── class_2/
│   └── ...
│
└── test/
    ├── class_1/
    ├── class_2/
    └── ...


Each class folder contains fish images belonging to that category.

⚙️ Technologies Used

Python

TensorFlow / Keras

ResNet50

Streamlit

NumPy

Pillow (PIL)

🔄 Project Workflow
1️⃣ Data Preprocessing

Images resized to 224 × 224

Pixel values processed using preprocess_input

Data augmentation applied:

Rotation

Zoom

Horizontal flip

2️⃣ Model Training

Loaded ResNet50 with include_top=False

Added custom layers:

Global Average Pooling

Dense layer

Dropout

Softmax output layer

Training strategy:

Initial training with frozen base layers

Fine-tuning top ResNet50 layers

3️⃣ Model Saving

The trained model was saved in two formats:

.keras → Used for Streamlit deployment

.h5 → Used for academic/project submission

final_resnet50_fish_classifier.keras
final_resnet50_fish_classifier.h5

4️⃣ Model Deployment

A Streamlit web application was developed to:

Upload fish images

Predict fish category

Display confidence scores

Show top-3 predictions

🚀 Streamlit Application
Features:

Image upload support (jpg, jpeg, png)

Real-time predictions

Confidence score display

Clean and simple UI

▶️ How to Run the Application


1. Create Virtual Environment (Optional but Recommended)
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate

2. Install Dependencies
pip install -r requirements.txt

3. Run Streamlit App

Make sure the model file is present in the project directory:

final_resnet50_fish_classifier.keras


Then run:

streamlit run app.py

📊 Output Example

Predicted Fish Category

Confidence Score (%)

Top 3 Predictions

🧪 Model Evaluation

Accuracy

Precision

Recall

F1-score

Confusion Matrix

ResNet50 achieved the highest accuracy among all evaluated models.

📁 Project Structure
Fish_classification_app/
│
├── app.py
├── final_resnet50_fish_classifier.keras
├── final_resnet50_fish_classifier.h5
├── README.md
└── requirements.txt


🧾 Conclusion

This project demonstrates the effectiveness of transfer learning for image classification tasks.
The deployed application provides a practical solution for real-time fish species identification with high accuracy.

👤 Author

Seenivasan D

📜 License

This project is for educational purposes.