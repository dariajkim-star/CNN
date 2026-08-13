#신경망 구성 libraries
import torch
import torch.nn as nn
import torch.optim as optim

#os관련 이미지 로딩
import os 
import matplotlib.pyplot as plt
from PIL import Image

from tqdm import tqdm

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision.models import get_model, vgg11, VGG11_Weights

#내가 만든 파일, 폴더에서 불러오기
from utils.DataLoader import get_data_loaders
from models.vgg import get_vgg_model
from models.resnet_pre import get_resnet_model
from train import train_one_epoch
from eval import evaluate
from utils.graph import draw_plot 


#전처리
#데이터셋로드
#훈련
#검증
#시각화

#데이터셋 준비
#커스텀데이터셋 클래스 정의
#커스텀 데이터 클래스 -> init, len, getitem이 반드시 존재



def run_epoch(model, history, epochs=10):
    device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
    print(torch.cuda.is_available())
    model.to(device) #gpu 쓸거면 이거 있어야함

    #에포크마다 train_one_epoch, evaluate를 호출하여 학습과 검증을 수행
    #오차함수, #최적화함수, #history dictionary 추가, 에포크 설정 

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters())

    
    best_acc = 0.0

    progress_bar = tqdm(range(1, epochs+1))

    for e in progress_bar:
        train_loss, train_acc = train_one_epoch(model, 
                                                train_loader, 
                                                criterion=criterion, 
                                                optimizer=optimizer, 
                                                device=device)
        val_loss, val_acc = evaluate(model, 
                                        valid_loader, 
                                        criterion=criterion, 
                                        device=device, 
                                        optimizer=optimizer)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)  
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        progress_bar.set_postfix({'train_loss': f'{train_loss:.2f}',
                                  'train_acc': f'{train_acc:.2f}',
                                  'val_loss': f'{val_loss: .2f}',
                                    'val_acc': f'{val_acc: .2f}'})

        if val_acc > best_acc:
            best_acc = val_acc
            save_path = f'./CIFAR10_VGG11_{e+1}epoch_{val_acc:.2f}.pth'
            torch.save(model.state_dict(), save_path)    
            tqdm.write(f'최고기록갱신 -> {e+1}에포크: {val_acc:.2f}')
            print(f'최고기록 ! {e+1}회 에포크 --> {val_acc:.2f}%') 
    


    return history

if __name__ == "__main__":
    train_loader, valid_loader = get_data_loaders()
    #vgg11 모델과 가중치를 로딩하는 함수
    model = get_resnet_model()
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

    #훈련이 끝났을 때 총 history를 반환
    model_history = run_epoch(model, history, epochs=100)
    #훈련 끝난 애를 넣어야지 history 넣으면 빈거니까!
    draw_plot(model_history, save_path=r'./result.jpg')