import os

dataset_path = "NEU-DET/train/images"

for category in os.listdir(dataset_path):
    category_path = os.path.join(dataset_path, category)

    if os.path.isdir(category_path):
        image_count = len(os.listdir(category_path))
        print(category, ":", image_count)
import matplotlib.pyplot as plt
import cv2

categories = os.listdir(dataset_path)

plt.figure(figsize=(12, 8))

for i, category in enumerate(categories):
    category_path = os.path.join(dataset_path, category)

    images = os.listdir(category_path)
    image_path = os.path.join(category_path, images[0])

    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    plt.subplot(2, 3, i + 1)
    plt.imshow(image)
    plt.title(category)
    plt.axis("off")

plt.tight_layout()
plt.show()       

print("\nIMAGE DIMENSIONS")

for category in categories:
    category_path = os.path.join(dataset_path, category)
    images = os.listdir(category_path)

    image_path = os.path.join(category_path, images[0])
    image = cv2.imread(image_path)

    print(category, ":", image.shape)

print("\nPIXEL INTENSITY")

for category in categories:
    category_path = os.path.join(dataset_path, category)
    images = os.listdir(category_path)

    image_path = os.path.join(category_path, images[0])
    image = cv2.imread(image_path)

    print(category, "Min:", image.min(), "Max:", image.max())

plt.figure(figsize=(8, 5))

gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

plt.hist(gray_image.ravel(), bins=256)

plt.title("Pixel Intensity Histogram")
plt.xlabel("Pixel Intensity")
plt.ylabel("Number of Pixels")

plt.show() 