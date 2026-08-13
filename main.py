#라벨만들기 위한 os, json
import os, json 
import matplotlib.pyplot as plt 
import cv2 
import re
import shutil #.sh / .bash
import numpy as np

#코드 소환하자
from Utils import augmentation as aug

from ultralytics import YOLO

# 생성 구조 (Ultralytics 표준):
#   Data/PeachDataset/yolo_dataset/
#     images/train/*.jpg
#     images/valid/*.jpg
#     labels/train/*.txt
#     labels/valid/*.txt


if __name__ == '__main__':
    # # aug.create_folder

    # #프로젝트용 코드 구현
    
    # #식욕감퇴짤이 싫다면 CV2.cvt(RGB2BGR)
    # #전처리를 기깔나게 하는 전 vs 후를 보여주는 코드 설계
    # fig, ax = plt.subplots(1,2)
    # #image.shape을 찍었는데 None 뜨면 경로오류
    # image = r'./Data/PeachDataset/peach_image/train/A220120XX_10391.jpg'
    # image = cv2.imread(image)
    # print(image.shape) #경로check

    # ax[0].imshow(image)

    # #1 좌우 / 0 위아래 / -1 대각선 
    # image, label = aug.flip_horizontal(image, None)
    # ax[1].imshow(image)
    # plt.show()
    # print(label)

    import albumentations as A  # Same import!

transform = A.Compose([
    A.RandomCrop(width=256, height=256),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.2),
])

image = r'./Data/PeachDataset/peach_image/train\A220120XX_10315.jpg'

image = cv2.imread(image)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

transform = transform(image=image)
transformed_image = transform["image"]

plt.imshow(transformed_image)
plt.show()
    # aug.pipe_augmentation()

