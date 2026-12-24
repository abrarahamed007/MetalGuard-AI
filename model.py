import tensorflow as tf
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

train_dataset = tf.keras.utils.image_dataset_from_directory(
    "NEU-DET/train/images",
    image_size=(128, 128),
    batch_size=32
)

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    "NEU-DET/validation/images",
    image_size=(128, 128),
    batch_size=32,
    shuffle=False
)

print("Dataset loaded successfully!")
print("Classes:", train_dataset.class_names)
print("Training batches:", len(train_dataset))
print("Validation batches:", len(validation_dataset))
model = tf.keras.Sequential([
    tf.keras.Input(shape=(128, 128, 3)),
    tf.keras.layers.Rescaling(1./255),

    tf.keras.layers.Conv2D(32, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2, 2)),

   tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
tf.keras.layers.MaxPooling2D((2, 2)),

tf.keras.layers.Flatten(),
tf.keras.layers.Dense(6, activation='softmax')
])

print(model.summary())
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("Model compiled successfully!")
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)
history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=10,
    callbacks=[early_stop]
)
model.save("metalguard_model.keras")
print("Model saved successfully!")
import matplotlib.pyplot as plt

plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')

plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')

plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()

loss, accuracy = model.evaluate(validation_dataset)

print("Validation Loss:", loss)
print("Validation Accuracy:", accuracy * 100, "%")

predictions = model.predict(validation_dataset)

predicted_classes = tf.argmax(predictions, axis=1)

print("Predictions generated successfully!")
print("First 10 predictions:", predicted_classes[:10].numpy())

actual_classes = np.concatenate([
    labels.numpy() for images, labels in validation_dataset
])

predicted_classes = predicted_classes.numpy()

print("Actual labels:", actual_classes[:10])
print("Predicted labels:", predicted_classes[:10])

cm = confusion_matrix(actual_classes, predicted_classes)

print("Confusion Matrix:")
print(cm)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=train_dataset.class_names,
    yticklabels=train_dataset.class_names
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("MetalGuard AI - Confusion Matrix")
plt.show()

report = classification_report(
    actual_classes,
    predicted_classes,
    target_names=train_dataset.class_names
)

print("Classification Report:")
print(report)