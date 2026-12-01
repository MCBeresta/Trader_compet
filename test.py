import torch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint = torch.load(
    r"D:\Repositories\Trader_compet\Logs\checkpoint_hidden=60,window=200,loss=Huber,lr=3e-3,layers=2,heads=1.pt",
    map_location=device
)
torch.save(checkpoint["model_state_dict"],'model_weights.pth')