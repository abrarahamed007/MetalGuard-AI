import cv2
import os

dataset_path = "NEU-DET/train/images"

image_path = os.path.join(dataset_path, "crazing")

images = os.listdir(image_path)

print("Number of crazing images:", len(images))

first_image = os.path.join(image_path, images[0])

image = cv2.imread(first_image)
resized_image = cv2.resize(image, (128, 128))

print("Resized image dimensions:", resized_image.shape)


print("Image loaded successfully:", image is not None)
print("Image dimensions:", image.shape)

normalized_image = resized_image / 255.0

print("Normalized pixel range:",
      normalized_image.min(),
      "to",
      normalized_image.max())