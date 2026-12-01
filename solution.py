import os
import torch
import numpy as np
from utils import DataPoint
from model import Model_1head
torch.backends.mkldnn.enabled = False
class PredictionModel:
    def __init__(self):
        # Ограничиваем потоки PyTorch под 1 vCPU платформы, чтобы избежать оверхеда
        # torch.set_num_threads(1)
        # torch.set_num_interop_threads(1)

        self.device = torch.device("cpu")
        torch.set_grad_enabled(False)


        # Включаем оптимизатор инференса в самом PyTorch (JIT/InferenceMode)
        self.model = Model_1head(hidden_size=60,num_layers=2)
        self.model.eval()
        self.model.to(self.device)

        current_dir = os.path.dirname(__file__)
        weights_path = os.path.join(current_dir, r"D:\Repositories\Trader_compet\Logs\checkpoint_50=_hidden_window_200_lr2.5e-3_one_head_L1loss_2_layers.pt")

        if os.path.exists(weights_path):
            state_dict = torch.load(weights_path, map_location=self.device)
            self.model.load_state_dict(state_dict['model_state_dict'])
            print("Weights loaded.")
        else:
            print(f"Warning: Weights not found!")


        self.seq_ix = None
        self.hidden_state = None

    def predict(self, data_point: DataPoint) -> np.ndarray | None:
        if data_point.seq_ix != self.seq_ix:
            self.seq_ix = data_point.seq_ix
            self.hidden_state = None

        features = torch.from_numpy(data_point.state).view(1, 1, 112)

        with torch.inference_mode():
            preds, self.hidden_state = self.model(
                features, self.hidden_state
                )

        if not data_point.need_prediction:
            return None

        return preds[0, 0].numpy()
