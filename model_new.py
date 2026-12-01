import torch
import torch.nn as nn

device = torch.device("cuda")
class Model(nn.Module):
    def __init__(self,input_size = 112,hidden_size=50,num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size = hidden_size,
            num_layers=num_layers,
            batch_first=True
        )
        self.fc = nn.Linear(hidden_size,2)
    def forward(self,x,hidden=None):
        out,h = self.lstm(x,hidden)
        predictions = self.fc(out)
        return predictions,h
lol = torch.load(r'D:\Repositories\Trader_compet\Logs\checkpoint_hidden=50,window=200,loss=Huber,lr=3e-3,layers=1,heads=1.pt')
torch.save(lol['model_state_dict'],r'model_weights.pth')