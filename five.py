import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt

# Load model
model = tf.keras.models.load_model("skin_cancer_model_v2.h5")

# Image path (Change this to test different images)
# IMAGE_PATH = r"D:\datasets\skin cancer dataset\train_cancer\benign\26.jpg" 
IMAGE_PATH = r"D:\datasets\skin cancer dataset\train_cancer\malignant\283.jpg"

IMG_SIZE = 224

# Load image for prediction
img = tf.keras.preprocessing.image.load_img(
    IMAGE_PATH, target_size=(IMG_SIZE, IMG_SIZE)
)

img_array = tf.keras.preprocessing.image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

# 1. Prediction
prediction = model.predict(img_array)[0][0]
is_malignant = prediction > 0.5

print(f"Prediction Score: {prediction:.4f}")
print("Classification:", "⚠️ Malignant" if is_malignant else "✅ Benign")

# Load original image for display
original_img = cv2.imread(IMAGE_PATH)
original_img = cv2.resize(original_img, (IMG_SIZE, IMG_SIZE))
original_img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)

if is_malignant:
    print("Generating Grad-CAM for Malignant case...")
    
    # --- Grad-CAM Logic (Only for Malignant) ---
    
    # Reconstruct model for Grad-CAM
    base_model = model.layers[0]
    classifier_layers = model.layers[1:]

    grad_model_input = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    conv_output = base_model(grad_model_input)
    x = conv_output
    for layer in classifier_layers:
        x = layer(x)
    grad_model_output = x

    grad_model = tf.keras.models.Model(
        inputs=grad_model_input,
        outputs=[conv_output, grad_model_output]
    )

    # Compute gradients
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    
    # Generate heatmap
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    heatmap = heatmap.numpy()

    # Overlay
    heatmap = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    superimposed_img = cv2.addWeighted(original_img, 0.6, heatmap, 0.4, 0)
    superimposed_img = cv2.cvtColor(superimposed_img, cv2.COLOR_BGR2RGB)

    # Display Side-by-Side
    plt.figure(figsize=(10, 5))
    
    plt.subplot(1, 2, 1)
    plt.title("Original Image")
    plt.imshow(original_img_rgb)
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title(f"Tumor Highlighted (Score: {prediction:.2f})")
    plt.imshow(superimposed_img)
    plt.axis("off")
    
    plt.show()

else:
    # --- Benign Case (No Grad-CAM) ---
    print("Benign case detected. Skipping heatmap generation.")
    
    plt.figure(figsize=(5, 5))
    plt.title(f"Benign - No Tumor (Score: {prediction:.2f})")
    plt.imshow(original_img_rgb)
    plt.axis("off")
    plt.show()
