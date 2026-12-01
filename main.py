import pandas as pd
import pyarrow.parquet as pq
import numpy as np
import torch
from tqdm import tqdm
import time
from pyexpat import features
from utils import weighted_pearson
from Dataloader import StockDataset
from torch.utils.data import Dataset, DataLoader
from model import Model_1head,Model_2_heads,Model_GRU
from torch.nn import L1Loss,HuberLoss
import random
import matplotlib.pyplot as plt
from train_funcs import train_model,pearson_loss
import os

device = torch.device("cuda")

if torch.cuda.is_available():
    print('cuda')
else:
    print('no cuda')


SEED = 49

# PyTorch
torch.manual_seed(SEED)

# CUDA (GPU)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)  # For multi-GPU setups

# NumPy
np.random.seed(SEED)

# Python's built-in random
random.seed(SEED)

path_train = r'D:\Repositories\Trader_compet\wnn_connectome_starterpack\datasets\train.parquet'
pf_train = pq.ParquetFile(path_train)
path_val= r'D:\Repositories\Trader_compet\wnn_connectome_starterpack\datasets\valid.parquet'
pf_val = pq.ParquetFile(path_val)

###################################

criterion = torch.nn.HuberLoss()



if __name__ == "__main__":


    epochs = 30

    model = Model_GRU().to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=3e-3
    )
    # checkpoint = torch.load(
    #     r"D:\Repositories\Trader_compet\Logs\checkpoint_GRU,dropout,hidden1=128,hidden2=256.pt",
    #     map_location=device
    # )
    #
    # model.load_state_dict(checkpoint["model_state_dict"])
    # optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    #
    # start_epoch = checkpoint["epoch"] + 1
    # best_gpc = checkpoint["val_GPC"]
    #
    # print("Загрузили эпоху:", checkpoint["epoch"])
    # print("Лучший GPC:", checkpoint["val_GPC"])

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
        min_lr=1e-6
    )

    _,_,_,_= train_model(
        pf_val=pf_val,
        pf_train=pf_train,
        optimizer=optimizer,
        criterion=criterion,
        model=model,
        batch_size=75,
        chunk_size=300,
        num_epochs=30,
        window=200,
        file_name = 'GRU,dropout,hidden1=128,hidden2=256,combinied_loss(Huber+pearson)',scheduler=scheduler,lambda_cor = 0.3
    )



    #
    # model = Model_2_heads(hidden_size=50).to(device)
    # optimizer = torch.optim.Adam(
    #     model.parameters(),
    #     lr=3e-3
    # )
    # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    #     optimizer,
    #     mode="max",
    #     factor=0.5,
    #     patience=3,
    #     min_lr=1e-6
    # )




    # _,_,_,_= train_model(
    #     pf_val=pf_val,
    #     pf_train=pf_train,
    #     optimizer=optimizer,
    #     criterion=criterion,
    #     model=model,
    #     batch_size=75,
    #     chunk_size=300,
    #     num_epochs=epochs,
    #     window=200,
    #     file_name = 'hidden=50,window=200,loss=Huber,lr=3e-3,layers=1,heads=2',scheduler=scheduler
    # )

    os.system("shutdown /s /t 240")
    # fig, axes = plt.subplots(2, 1, figsize=(8, 6))
    # axes[0].plot(epochs, np.array(MAE_train) * 100, label="Train MAE")
    # axes[0].plot(epochs, np.array(MAE_val) * 100, label="Validation MAE")
    # axes[0].set_title("MAE_ERROR")
    # axes[0].legend()
    # axes[0].grid()
    #
    # axes[1].plot(epochs, GPC_train, label="train")
    # axes[1].plot(epochs, GPC_val, label='validation')
    # axes[1].set_title("GPC")
    # axes[1].legend()
    # axes[1].grid()
    #
    # plt.tight_layout()
    # plt.show()

















