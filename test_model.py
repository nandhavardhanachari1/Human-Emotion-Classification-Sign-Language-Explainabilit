import tensorflow as tf

model = tf.keras.models.load_model("models/sign_language_model.h5")
print("Output shape:", model.output_shape)