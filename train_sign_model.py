import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

# Load dataset
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train = datagen.flow_from_directory(
    "data",
    target_size=(64,64),
    color_mode="grayscale",
    class_mode="categorical",
    subset="training"
)

val = datagen.flow_from_directory(
    "data",
    target_size=(64,64),
    color_mode="grayscale",
    class_mode="categorical",
    subset="validation"
)

# Build model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(64,64,1)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(train.num_classes, activation='softmax')
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Train
model.fit(train, validation_data=val, epochs=10)

# Save model
model.save("models/sign_language_model.h5")

print("✅ Model trained and saved!")