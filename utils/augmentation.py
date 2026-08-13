import cv2
import numpy as np
import shutil
import random
import matplotlib.pyplot as plt
from tqdm import tqdm

#경로 + globe 조합으로 많이 씀. 
from pathlib import Path

#가장 기본이 되는 경로 ( YOLO aug.의 경로)
BASE_DIR = Path(r'C:\Users\user\Downloads\0812_3\Data')
#출발점
SRC_DIR = BASE_DIR/'PeachDataset'/'YoloDataset'
#도착점
DST_DIR = BASE_DIR/'YoloAugmentation'

#1. 증강된 데이터셋을 구성하기 위한 준비
def create_folder(src_folder, dst_folder):
    #YOLO 데이터셋에 대해 복사 -> 증강(이미지)
        #디렉토리 있는지 확인, 복사
    
        source_dir = r'./Data/PeachDataset/YoloDataset'
    
        destination_dir = r'./Data/YoloAugmentation'
    
            # if not os.path.exists(destination_dir):
            #     os.mkdir(destination_dir)
    
    
        shutil.copytree(src_folder, dst_folder)
        print(f'복사완료 : {dst_folder}')


def augmentation_image(image, Label):
        #'''이미지 1장(image)에 대해서 랜덤한 증강 조합 적용'''

    # print('랜덤한 숫자 실행: ' , random.random())

    # return image, Label

#1/2확률로 이미지에게 저걸 해주겠다
    if random.random() <0.5: #e.g. 주사위 던졌는데 n개가 나오면 flip하겠다.  
        image, Label = flip_horizontal(image, Label)
    if random.random() <0.5:
        image, Label = flip_vertical(image, Label)

    # if random.random() <0.5:
    #     image, Label = rotate(image, Label)
    # if random.random() <0.5:
    #     image, Label = translate(image, Label)

    # if random.random() <0.5:
    #     image, Label = gaussian_blur(image, Label)
    # if random.random() <0.5:
    #     image, Label = gaussian_noise(image, Label)

    # if random.random() <0.5:
    #     image, Label = adjust_brightness(image, Label)
    # if random.random() <0.5:
    #     image, Label = adjust_contrast(image, Label)

    return image, Label


#욜로 라벨을 분리, cls, cx, cy, w, h로 로드 
#라벨 줍줍
def load_yolo_label(label_path):
    boxes = []
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue

            cls, cx, cy, w, h = int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])

            boxes.append((cls, cx, cy, w, h))

        return boxes 
    
#라벨을 저장하는 함수    
def save_yolo_label(label_path, labels):
    lines = [f'{cls}    {cx:.6f}   {cy:.6f}    {w:.6f}    {h:.6f}' for cls, cx, cy, w, h in labels]
    with open(label_path, 'w') as f:
        f.write('\n'.join(lines))
        
#최종 증강 파이프라인

#나의 train image, labels -> 모두 증강하는 반복문
def pipe_augmentation(n=3):
    image_dir= DST_DIR/'images'/'train'
    label_dir= DST_DIR/'labels'/'train'

    #glob
    #*(all).jpg -> jpg로 끝나는 모든 파일 
    #sorted -> 정렬 / 오름차순 작-> 큰, a->z, ㄱ->ㅎ
    #image_files는 이미지 파일에 있는 모든 그림 파일

    image_files = sorted(image_dir.glob('*.jpg'))
    print(f'증강 프로세스 시작: {len(image_files)} 파일을 {n}배 증강')
    print(image_files)

    for image_path in tqdm(image_files, desc='Augmentation processing ...'):
        filename = image_path.stem #.stem 짱 좋음!!!! 이름만 줌. 패스리브 조음. 
        # print(filename)
        
        label_path = label_dir / f'{filename}.txt'

        image = cv2.imread(str(image_path))
        label = load_yolo_label(label_path)

        for i in range(n):
            augmented_image, augmented_label = augmentation_image(image, label)
            out_name = f'{filename}_{i}'
            cv2.imwrite(str(image_dir/f'{out_name}.jpg'), augmented_image)
            save_yolo_label(str(label_dir/f'{out_name}.txt'), augmented_label)
            # print(label)
            # plt.imshow(augmented_image)
            # plt.show()
            # print(label, '->', augmented_label)
            

        break

        # image = cv2.imread(str(image_path))
        # plt.imshow(image)

#3. 실제 증강 함수 (강건성 높이기 = data 이빠이~~~~~~~~~~)
def flip_horizontal(image, Label):

    #opencv에 설정된 이미지 뒤집기 함수(flip) -> 1(좌우)
    image = cv2.flip(image, 1)
    #좌우를 뒤집는데 라벨이 0<라벨<1 이니까 1-cx를 하면 뒤집은 라벨
    Label = [(cls, 1.0-cx, cy, w, h) for cls, cx, cy, w, h in Label]

    return image, Label


def flip_vertical(image, Label):
    image = cv2.flip(image, 0)
    Label = [(cls, cx, 1.0-cy, w, h) for cls, cx, cy, w, h in Label]

    return image, Label