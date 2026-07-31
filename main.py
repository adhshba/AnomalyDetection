from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity as ssim


def red_mask(img_path):
    img = cv2.imread(img_path)
    hsv = cv2.cvtColor(img, code=cv2.COLOR_BGR2HSV)
    lower_red_1 = np.array([0, 50, 50])
    upper_red_1 = np.array([10, 255, 255])
    lower_red_2 = np.array([170, 50, 50])
    upper_red_2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower_red_1, upper_red_1)
    mask2 = cv2.inRange(hsv, lower_red_2, upper_red_2)
    mask = mask1 | mask2
    return mask


def bbox():
    for i in range(4, 10):
        img = cv2.imread(f"print_01/box_{i}.jpg")
        # hsv = cv2.cvtColor(img, code=cv2.COLOR_BGR2HSV)
        # lower_red_1 = np.array([0, 50, 50])
        # upper_red_1 = np.array([10, 255, 255])
        # lower_red_2 = np.array([170, 50, 50])
        # upper_red_2 = np.array([180, 255, 255])
        #
        # mask1 = cv2.inRange(hsv, lower_red_1, upper_red_1)
        # mask2 = cv2.inRange(hsv, lower_red_2, upper_red_2)
        # mask = mask1 | mask2

        mask = red_mask(f"print_01/box_{i}.jpg")

        #height, width, _ = img.shape
        height, width = 309, 506
        ys, xs = np.where(mask > 0)
        y_high, y_low = np.max(ys), np.min(ys)
        x_right, x_left = np.max(xs), np.min(xs)
        print(y_low, y_high, x_left, x_right)
        #logo_crop = img[y_low:y_high, x_left:x_right]
        logo_crop = img[y_low - 5:y_high + 5, x_left - 5:x_right + 5]
        resized = cv2.resize(logo_crop, (width, height))
        cv2.imwrite(f"print_01/bbox_0{i}.png", resized)


def padding():
    for i in range(4, 10):
        img = cv2.imread(f"print_01/bbox_0{i}.png")
        # hsv = cv2.cvtColor(img, code=cv2.COLOR_BGR2HSV)
        # lower_red_1 = np.array([0, 50, 50])
        # upper_red_1 = np.array([10, 255, 255])
        # lower_red_2 = np.array([170, 50, 50])
        # upper_red_2 = np.array([180, 255, 255])
        #
        # mask1 = cv2.inRange(hsv, lower_red_1, upper_red_1)
        # mask2 = cv2.inRange(hsv, lower_red_2, upper_red_2)
        # mask = mask1 | mask2

        mask = red_mask(f"print_01/bbox_0{i}.png")

        height, width, _ = img.shape
        ys, xs = np.where(mask > 0)

        # points = np.column_stack((xs, ys))
        # rect = cv2.minAreaRect(points)
        # angle = rect[-1]
        # print(angle)

        y_high, y_low = np.max(ys), np.min(ys)
        x_right, x_left = np.max(xs), np.min(xs)

        y_mid, x_mid = (y_high + y_low) // 2, (x_left + x_right) // 2
        half_width, half_height = width // 2 - 5, height // 2 - 5

        logo_crop = img[y_mid - half_height:y_mid + half_height, x_mid - half_width:x_mid + half_width]
        cv2.imwrite(f"print_01/padding_0{i}.png", logo_crop)


#bbox()
#padding()


print("first box\tsecond box\tscore")
max_score = 0
table = np.zeros((7, 13))
for i in range(1, 8):
    for j in range(i + 1, 14):
        # img1 = cv2.imread(f"print_01/padding_0{i}.png")
        # img2 = cv2.imread(f"print_01/padding_0{j}.png")
        if i > 7:
            mask1 = red_mask(f"print_01/anomaly_0{i - 7}.png")
        else:
            mask1 = red_mask(f"print_01/normal_0{i}.png")
        if j > 7:
            mask2 = red_mask(f"print_01/anomaly_0{j - 7}.png")
        else:
            mask2 = red_mask(f"print_01/normal_0{j}.png")
        score, diff = ssim(mask1, mask2, full=True)
        max_score = max(1 - score, 0)
        table[i - 1, j - 1] = max_score
        print(f"{i}\t{j}\t{1 - score}")

table = pd.DataFrame(table, columns=[f"{i} normal" if i <= 7 else f"{i} defect" for i in range(1, 14)])
print(table)
threshold = max_score

mask1 = red_mask(f"print_01/normal_01.png")
print("first_box\tsecond_box\tscore\tis_normal")
for i in range(2, 14):
    if i <= 7:
        mask2 = red_mask(f"print_01/normal_0{i}.png")
    else:
        mask2 = red_mask(f"print_01/anomaly_0{i - 7}.png")
    score, diff = ssim(mask1, mask2, full=True)
    max_score = max(1 - score, 0)
    if i <= 7:
        print(f"{1}\t\t{i}\t\t{1 - score}\t\tnormal")
    else:
        print(f"{1}\t\t{i}\t\t{1 - score}\t\tnot normal")

img1 = cv2.imread(f"print_01/normal_01.png")
blur_gs1 = cv2.cvtColor(cv2.GaussianBlur(img1, (5, 5), 0), code=cv2.COLOR_BGR2GRAY)

print("first_box\tsecond_box\tscore\tis_normal")
for i in range(2, 14):
    if i <= 7:
        img2 = cv2.imread(f"print_01/normal_0{i}.png")
    else:
        img2 = cv2.imread(f"print_01/anomaly_0{i - 7}.png")
    blur_gs2 = cv2.cvtColor(cv2.GaussianBlur(img2, (5, 5), 0), code=cv2.COLOR_BGR2GRAY)

    score, diff = ssim(blur_gs1, blur_gs2, full=True)
    max_score = max(1 - score, max_score)
    if i <= 7:
        print(f"{1}\t\t{i}\t\t{1 - score}\t\tnormal")
    else:
        print(f"{1}\t\t{i}\t\t{1 - score}\t\tnot normal")