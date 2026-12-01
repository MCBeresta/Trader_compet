import torch
import pandas as pd
import torch.nn as nn

class Model_2_heads(nn.Module):
    def __init__(self,hidden_size ,num_layers,input_size = 112):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size = hidden_size,
            num_layers=num_layers,
            batch_first=True
        )
        self.fc1 = nn.Linear(hidden_size,1)
        self.fc2 = nn.Linear(hidden_size, 1)
    def forward(self,x,hidden=None):
        out,h = self.lstm(x,hidden)
        t0 = self.fc1(out)
        t1=self.fc2(out)
        output = torch.cat([t0, t1], dim=-1)
        return output,h

class Model_1head(nn.Module):
    def __init__(self,hidden_size,num_layers ,input_size = 112):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size = hidden_size,
            num_layers=num_layers,
            batch_first=True
        )
        self.fc1 = nn.Linear(hidden_size,2)
    def forward(self,x,hidden=None):
        out, hidden = self.lstm(x, hidden)
        return self.fc1(out), hidden

class Model_GRU(nn.Module):
    def __init__(self,hidden_size_1=128,hidden_size_2=256,input_size=112):
        super().__init__()
        self.gru_1 = nn.GRU(input_size=input_size,hidden_size=hidden_size_1,batch_first=True)
        self.gru_2=nn.GRU(input_size=hidden_size_1,hidden_size=hidden_size_2,batch_first=True)
        self.fc=nn.Linear(hidden_size_2,2)
        self.dropout = nn.Dropout(0.2)
    def forward(self,x,hidden_1 = None,hidden_2 = None):
        out,hidden_1 = self.gru_1(x,hidden_1)
        out = self.dropout(out)
        out,hidden_2 = self.gru_2(out,hidden_2)
        out = self.fc(out)
        return out,hidden_1,hidden_2
