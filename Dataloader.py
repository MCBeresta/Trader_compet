import pandas as pd
from torch.utils.data import Dataset, DataLoader
import numpy as np
import torch
class StockDataset(Dataset):
    def __init__(self, X, Y):
        self.X = X
        self.Y = Y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        X_window = self.X[idx, :, :]
        Y_window = self.Y[idx, :, :]

        return X_window, Y_window