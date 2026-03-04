from sklearn.datasets import load_digits
import cv2
import numpy as np

digits = load_digits()

for i in range(10):

    img = digits.images[i]

    # scale to 0–255
    img = (img * 16).astype(np.uint8)

    # enlarge for viewing (but keep structure)
    img = cv2.resize(img, (64,64), interpolation=cv2.INTER_NEAREST)

    cv2.imwrite(f"digit_{i}.png", img)

print("Correct digit images created")