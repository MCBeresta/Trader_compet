
import pandas as pd
import pyarrow.parquet as pq
import numpy as np
import torch
from torch.nn.functional import huber_loss
from tqdm import tqdm
import time
from pyexpat import features
from utils import weighted_pearson
from Dataloader import StockDataset
from torch.utils.data import Dataset, DataLoader
from model import Model_1head,Model_2_heads
from torch.nn import L1Loss,HuberLoss
import random
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
path_train = r'D:\Repositories\Trader_compet\wnn_connectome_starterpack\datasets\train.parquet'
pf_train = pq.ParquetFile(path_train)
drop_cols = ["seq_ix", "step_in_seq","need_prediction", "t0", "t1"]
features = [col for col in pf_train.schema.names if col not in drop_cols]



############################################################################################
def global_wp(targets, predictions, need_prediction, is_scored):
    y = np.asarray(targets, dtype=np.float32)
    p = np.asarray(predictions, dtype=np.float32)
    need = np.asarray(need_prediction, dtype=bool)
    scored = np.asarray(is_scored, dtype=bool)
    if y.ndim != 2 or y.shape[1] != 2 or p.shape != y.shape:
        raise ValueError("expected targets and predictions of shape (N, 2)")
    if need.shape != (len(y),) or scored.shape != need.shape:
        raise ValueError("incorrect mask shape")
    if not np.isfinite(y).all() or not np.isfinite(p[need]).all():
        raise ValueError("nonfinite target or required prediction")
    mask = need & scored
    if not mask.any():
        raise ValueError("no rows selected by the scoring mask")
    return float(np.mean([
        weighted_pearson(y[mask, k], p[mask, k]) for k in range(2)
    ]))


def pearson_loss(pred, target, eps=1e-8):
    # Повторяем clipping метрики
    pred = pred.clamp(-2.0, 2.0)
    target = target.clamp(-2.0, 2.0)

    weights = np.abs(target)
    total = weights.sum()
    target_mean = np.sum(weights * target) / total
    prediction_mean = np.sum(weights * pred) / total

    target_centered = target - target_mean()
    prediction_centered = pred - prediction_mean(dim=0, keepdim=True)

    pred = pred - pred.mean(dim=0, keepdim=True)
    target = target - target.mean(dim=0, keepdim=True)

    cov = (pred * target).mean(dim=0)
    pred_std = pred.square().mean(dim=0).sqrt()
    target_std = target.square().mean(dim=0).sqrt()

    corr = cov / (pred_std * target_std + eps)
    return 1.0 - corr.mean()


def get_chunk(pf,start,end,bool_train):
    n = end - start
    X=np.empty((n,20000,112),dtype=np.float32)
    Y=np.empty((n,20000,2),dtype=np.float32)
    need_preds=np.empty((n,20000),dtype=np.bool)
    is_scoreds=np.empty((n,20000),dtype=np.bool)
    t_read = 0.0
    t_copy=0.0
    t_mask=0.0
    t_convert=0.0

    columns = features + ["t0", "t1"]

    if not bool_train:
        columns += ["need_prediction", "is_scored"]



    for j, i in enumerate(range(start, end)):
        #Чтение из паркета
        t0=time.perf_counter()
        table = pf.read_row_group(
            i,
            columns=columns
        )
        t_read = t_read + time.perf_counter() - t0
        arr = np.array(table)

        #Копирование в массив
        t0=time.perf_counter()

        X[j] = arr[:,:112]
        Y[j] = arr[:,112:114]
        t_copy += time.perf_counter() - t0

        #Маски ебливые
        t0 = time.perf_counter()
        if bool_train:
            need_preds[j, :99] = False
            need_preds[j, 99:] = True

            is_scoreds[j, :99] = False
            is_scoreds[j, 99:] = True

        else:
            need_preds[j] = np.array(table["need_prediction"])
            is_scoreds[j] = np.array(table["is_scored"])
        t_mask += time.perf_counter() - t0

    #Конвертация
    t0 = time.perf_counter()
    X = torch.from_numpy(X)
    Y = torch.from_numpy(Y)
    is_scored = torch.from_numpy(is_scoreds)
    need_pred = torch.from_numpy(need_preds)
    t_convert += time.perf_counter() - t0

    ###ВЫВОД ИНФЫ#####
    print(f'Chunk {start}:{end}')
    print(f't_read = {t_read}')
    print(f't_write = {t_copy}')
    print(f't_masks = {t_mask}')
    print(f't_convert = {t_convert}')
    print(' -------------------------------')
    print(f' Total time = {t_read + t_copy + t_mask + t_convert}')
    return X,Y,is_scored,need_pred





def create_dataloaders(start,end,pf,batch_size,bool_train):

    data=get_chunk(pf,start,end,bool_train)
    X_train=data[0]
    Y_train = data[1]

    train_dataset = StockDataset(X_train,Y_train)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )
    is_scored=data[2]
    need_pred=data[3]
    return train_loader,is_scored,need_pred


import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm



def fit_one_epoch(model, pf, criterion, window, chunk_size, batch_size, optimizer,lambda_cor):

    all_preds = []
    all_targets = []
    all_need = []
    all_scored = []

    total_loss = 0.0
    total_elements = 0

    model.train()

    for step in tqdm(
        range(0, pf.num_row_groups, chunk_size),
        desc="Train chunks"
    ):

        dataloader, is_scored, need_pred = create_dataloaders(
            start=step,
            end=min(step + chunk_size, pf.num_row_groups),
            pf=pf,
            batch_size=batch_size,
            bool_train=1
        )

        for batch_idx, (X_batch, Y_batch) in enumerate(
            tqdm(dataloader, desc="Batches", leave=False)
        ):

            h1 = None
            h2 = None

            batch_start = batch_idx * batch_size
            batch_end = batch_start + X_batch.shape[0]

            batch_is_scored = is_scored[batch_start:batch_end]
            batch_need_pred = need_pred[batch_start:batch_end]

            X_batch = X_batch.to(device, non_blocking=True)
            Y_batch = Y_batch.to(device, non_blocking=True)

            # Прогрев
            with torch.no_grad():
                _, hidden1,hidden2 = model(X_batch[:, :99, :], h1,h2)
                h1=hidden1.detach()
                h2 = hidden2.detach()
            # Обработка окон
            for i in range(99, X_batch.shape[1], window):

                end = min(i + window, X_batch.shape[1])

                optimizer.zero_grad()

                preds, hidden1,hidden2 = model(
                    X_batch[:, i:end, :],
                    h1,h2
                )

                y_true = Y_batch[:, i:end, :]

                huber_loss = criterion(preds, y_true)
                loss = huber_loss + lambda_cor * pearson_loss(preds, y_true)

                loss.backward()
                optimizer.step()

                h1 =hidden1.detach()
                h2 = hidden2.detach()

                # Суммируем loss с учётом числа элементов
                num_elements = y_true.numel()

                total_loss += loss.detach().item() * num_elements
                total_elements += num_elements

                # Сохраняем данные для метрики на подмножестве
                if step > 8000:

                    all_preds.append(
                        preds.detach().cpu().reshape(-1, 2)
                    )

                    all_targets.append(
                        y_true.detach().cpu().reshape(-1, 2)
                    )

                    all_need.append(
                        batch_need_pred[:, i:end].reshape(-1)
                    )

                    all_scored.append(
                        batch_is_scored[:, i:end].reshape(-1)
                    )

    # Средний loss за эпоху
    loss_epoch = total_loss / total_elements

    predictions = torch.cat(all_preds, dim=0).numpy()
    targets = torch.cat(all_targets, dim=0).numpy()
    need_prediction = torch.cat(all_need, dim=0).numpy()
    is_scored = torch.cat(all_scored, dim=0).numpy()

    # print("predictions:", predictions.shape)
    # print("targets:", targets.shape)
    # print("need_prediction:", need_prediction.shape)
    # print("is_scored:", is_scored.shape)

    score = global_wp(
        targets,
        predictions,
        need_prediction,
        is_scored
    )

    return score, loss_epoch


def eval_one_epoch(model, pf, window, chunk_size, batch_size):
    model.eval()
    all_preds = []
    all_targets = []
    all_need = []
    all_scored = []
    Losses_epoch = []
    with torch.no_grad():

        for step in tqdm(
            range(0, pf.num_row_groups, chunk_size),
            desc="Validation chunks"
        ):

            dataloader, is_scored, need_pred = create_dataloaders(
                start=step,
                end=min(step + chunk_size, pf.num_row_groups),
                pf=pf,
                batch_size=batch_size,
                bool_train=0
            )
            Losses_chank = []
            for batch_idx, (X_batch, Y_batch) in enumerate(tqdm(
                    dataloader,
                    desc="Batches",
                    leave=False
            )):
                h1 = None
                h2 = None
                batch_start = batch_idx * batch_size
                batch_end = batch_start + X_batch.shape[0]

                batch_is_scored = is_scored[batch_start:batch_end]
                batch_need_pred = need_pred[batch_start:batch_end]

                X_batch = X_batch.to(device, non_blocking=True)
                Y_batch = Y_batch.to(device, non_blocking=True)

                batch_is_scored = batch_is_scored.to(device)
                batch_need_pred = batch_need_pred.to(device)


                # ПРОГРЕВ
                _, hidden1,hidden2 = model(
                    X_batch[:, :99, :],
                    h1,h2
                )

                h1 = hidden1.detach()
                h2 = hidden2.detach()
                Losses_batch=[]
                # ОКНА
                for i in range(99, X_batch.shape[1], window):

                    end = min(i + window, X_batch.shape[1])

                    preds, hidden1,hidden2 = model(
                        X_batch[:, i:end, :],
                        h1,h2
                    )

                    h1 = hidden1.detach()
                    h2 = hidden2.detach()
                    Losses_batch.append(
                        torch.abs(preds - Y_batch[:, i:end, :]).mean().item()
                    )
                    all_preds.append(
                        preds.reshape(-1, 2)
                    )

                    all_targets.append(
                        Y_batch[:, i:end, :].reshape(-1, 2)
                    )

                    all_need.append(
                        batch_need_pred[:, i:end].reshape(-1)
                    )

                    all_scored.append(
                        batch_is_scored[:, i:end].reshape(-1)
                    )
                Losses_chank.append(
                    np.mean(Losses_batch)
                )
            Losses_epoch.append(np.array(Losses_chank).mean())
    Loss = np.array(Losses_epoch).mean()
    predicts = torch.cat(all_preds, dim=0).cpu().numpy()
    targets = torch.cat(all_targets, dim=0).cpu().numpy()
    need = torch.cat(all_need, dim=0).cpu().numpy()
    scored = torch.cat(all_scored, dim=0).cpu().numpy()
    # print("predictions:", predicts.shape)
    # print("targets:", targets.shape)
    # print("need_prediction:", need.shape)
    # print("is_scored:", is_scored.shape)


    score = global_wp(
        targets,
        predicts,
        need,
        scored
    )

    return score,Loss

def train_model(model, pf_val,pf_train, criterion, window, chunk_size, batch_size,num_epochs,optimizer,file_name,scheduler,lambda_cor,Best_gpc = 0):
    GPC_train = []
    GPC_val = []
    MAE_train = []
    MAE_val = []
    BEST_GPC = Best_gpc
    for i in range(num_epochs):

        print(f'\n--------\nepoch : {i}\n--------')
        train_metrics=fit_one_epoch(pf=pf_train,model=model,window=window,chunk_size=chunk_size,batch_size=batch_size,criterion=criterion,optimizer=optimizer,lambda_cor = lambda_cor)
        print(f"Train_GPC = {train_metrics[0]}")
        print(f"Train_MAE = {train_metrics[1]}")
        val_metrics=eval_one_epoch(pf=pf_val,model=model,window=window,batch_size=batch_size,chunk_size=chunk_size)
        print(f"Val_GPC = {val_metrics[0]}")
        print(f"Val_MAE = {val_metrics[1]}")
        GPC_train.append(train_metrics[0])
        GPC_val.append(val_metrics[0])
        MAE_train.append(train_metrics[1])
        MAE_val.append(val_metrics[1])
        with open(rf"D:\Repositories\Trader_compet\Logs\{file_name}.txt","a",encoding="utf-8") as f:
            f.write(f'Epoch {i}\n')
            f.write(f'GPC_Train = {train_metrics[0]}, MAE_Train = {train_metrics[1]} \n')
            f.write(f'GPC_val = {val_metrics[0]}, MAE_val = {val_metrics[1]} \n')
            f.write('------------------------\n')
        metric= val_metrics[0]
        scheduler.step(metric)
        if val_metrics[0] > BEST_GPC:
            BEST_GPC = val_metrics[0]

            with open(rf"Logs\{file_name}.txt", "a", encoding="utf-8") as f:
                f.write(f"*** NEW BEST GPC : {BEST_GPC} *** \n")

            torch.save({
                    "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": i,
                "val_GPC": val_metrics[0],
                "train_GPC": train_metrics[0]
            }, rf"Logs\Best_gpc_checkpoint_{file_name}.pt")


            torch.save({
                    "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": i,
                "val_GPC": val_metrics[0],
                "train_GPC": train_metrics[0]
            }, rf"Logs\epoch_{i}_checkpoint__{file_name}.pt")
    return GPC_train,GPC_val, MAE_train, MAE_val