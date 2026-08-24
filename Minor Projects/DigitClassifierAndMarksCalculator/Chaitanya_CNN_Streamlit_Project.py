# CNN Image Classification and Streamlit Application
# Dataset: MNIST
# Project Type: Individual Minor Project

# =====================================================
# PART A: CNN IMAGE CLASSIFICATION (MNIST)
# =====================================================

#Step 1: Import Required Libraries

# Import required libraries

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical

#Step 2: Load the MNIST Dataset

# Load the MNIST dataset

(X_train, y_train), (X_test, y_test) = mnist.load_data()

#Step 3: Display Dataset Information

# Display the shape of the dataset

print("Training Images Shape :", X_train.shape)
print("Training Labels Shape :", y_train.shape)

print("Testing Images Shape :", X_test.shape)
print("Testing Labels Shape :", y_test.shape)

print("\nNumber of Classes :", len(np.unique(y_train)))
print("Class Labels :", np.unique(y_train))

#Step 4: Display Sample Images

# Display sample images from the dataset

plt.figure(figsize=(10,5))

for i in range(10):
    plt.subplot(2,5,i+1)
    plt.imshow(X_train[i], cmap="gray")
    plt.title("Label: " + str(y_train[i]))
    plt.axis("off")

plt.tight_layout()
plt.show()

#Step 5: Preprocess the Dataset

# Normalize the pixel values

X_train = X_train / 255.0
X_test = X_test / 255.0

# Reshape the images for CNN input

X_train = X_train.reshape(-1,28,28,1)
X_test = X_test.reshape(-1,28,28,1)

# Convert labels into one-hot encoding

y_train = to_categorical(y_train)
y_test = to_categorical(y_test)

print("Training Image Shape :", X_train.shape)
print("Testing Image Shape :", X_test.shape)

#Step 6: Create the CNN Model

# Create the CNN model

model = Sequential()

model.add(Conv2D(32,(3,3),activation="relu",input_shape=(28,28,1)))
model.add(MaxPooling2D(pool_size=(2,2)))

model.add(Conv2D(64,(3,3),activation="relu"))
model.add(MaxPooling2D(pool_size=(2,2)))

model.add(Flatten())

model.add(Dense(128,activation="relu"))

model.add(Dense(10,activation="softmax"))

#Step 7: Display Model Summary
# Display the model summary

model.summary()

#Step 8: Compile the Model

# Compile the CNN model

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

#Step 9: Train the CNN Model

# Train the CNN model

history = model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=64,
    validation_split=0.2
)

#Step 10: Evaluate the Model
# Evaluate the model

loss, accuracy = model.evaluate(X_test, y_test)

print("Test Loss :", loss)
print("Test Accuracy :", accuracy)

#Step 11: Plot Training and Validation Accuracy

# Plot Training and Validation Accuracy

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy")
plt.legend()

plt.show()

#Step 12: Plot Training and Validation Loss

# Plot Training and Validation Loss

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()

plt.show()

#Step 13: Predict the Test Images

# Predict the test images

predictions = model.predict(X_test)

predicted_labels = np.argmax(predictions, axis=1)
actual_labels = np.argmax(y_test, axis=1)

#Step 14: Display Actual and Predicted Labels

# Display actual and predicted labels

plt.figure(figsize=(12,6))

for i in range(10):
    plt.subplot(2,5,i+1)
    plt.imshow(X_test[i].reshape(28,28), cmap="gray")
    plt.title(f"Actual: {actual_labels[i]}\nPredicted: {predicted_labels[i]}")
    plt.axis("off")

plt.tight_layout()
plt.show()

#Step 15: Display Correct Predictions

# Display Correct Predictions

correct_indices = np.where(predicted_labels == actual_labels)[0]

plt.figure(figsize=(12,6))

for i in range(10):
    index = correct_indices[i]

    plt.subplot(2,5,i+1)
    plt.imshow(X_test[index].reshape(28,28), cmap="gray")
    plt.title(f"Actual: {actual_labels[index]}\nPredicted: {predicted_labels[index]}")
    plt.axis("off")

plt.tight_layout()
plt.show()

#Step 16: Display Incorrect Predictions

# Display Incorrect Predictions

incorrect_indices = np.where(predicted_labels != actual_labels)[0]

plt.figure(figsize=(12,6))

for i in range(10):
    index = incorrect_indices[i]

    plt.subplot(2,5,i+1)
    plt.imshow(X_test[index].reshape(28,28), cmap="gray")
    plt.title(f"Actual: {actual_labels[index]}\nPredicted: {predicted_labels[index]}")
    plt.axis("off")

plt.tight_layout()
plt.show()

#Step 17: Conclusion

# Display the conclusion

print("Conclusion")
print("The CNN model successfully classified handwritten digits using the MNIST dataset.")
print("The model achieved high test accuracy and correctly predicted most of the images.")
print("Further improvements can be made by increasing the number of epochs or adding more CNN layers.")

# =====================================================
# PART B: STREAMLIT APPLICATION
# =====================================================
import streamlit as st

#Step 1 : Import the Required Library

#Step 2 : Create the App Title

# Display the title of the application



st.title("Student Marks Calculator App")

st.sidebar.title("Student Marks Calculator")

st.write("Enter the marks of five subjects to calculate the Total, Average, Percentage and Grade.")


#Step 3 :  Get marks from the user

mark1 = st.number_input("Enter Marks for Subject 1", min_value=0.0, max_value=100.0)
mark2 = st.number_input("Enter Marks for Subject 2", min_value=0.0, max_value=100.0)
mark3 = st.number_input("Enter Marks for Subject 3", min_value=0.0, max_value=100.0)
mark4 = st.number_input("Enter Marks for Subject 4", min_value=0.0, max_value=100.0)
mark5 = st.number_input("Enter Marks for Subject 5", min_value=0.0, max_value=100.0)

#Step 4 : Calculate Results

if st.button("Calculate Result"):

    total = mark1 + mark2 + mark3 + mark4 + mark5

    average = total / 5

    percentage = (total / 500) * 100


    if percentage >= 90:
        grade = "A+"

    elif percentage >= 80:
        grade = "A"

    elif percentage >= 70:
        grade = "B"

    elif percentage >= 60:
        grade = "C"

    elif percentage >= 50:
        grade = "D"

    else:
        grade = "F"


    st.subheader("Result")

    st.write("Total Marks :", total)

    st.write("Average Marks :", average)

    st.write("Percentage :", round(percentage,2), "%")

    st.write("Grade :", grade)


    if grade == "F":
        st.error("Result : Fail")

    else:
        st.success("Result : Pass")

#Step 8 : Invalid Input Handling

# Display an instruction message

st.info("Please enter marks between 0 and 100 for all subjects.")
