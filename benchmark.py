import os
import time
import numpy as np
import torch

from model import Model_1head
from utils import DataPoint
from solution import PredictionModel
import random

# Ограничиваем PyTorch одним потоком
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
SEED = 49



def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    all_time = 0
    # Python's built-in random
    random.seed(SEED)
    statests = np.random.randn(10,20000, 112).astype(np.float32)
    print("CPU threads:", torch.get_num_threads())
    print("Inter-op threads:", torch.get_num_interop_threads())
    model = PredictionModel()
    for i in range(10):
        states = statests[i,:,:]
        for i in range(100):
            dp = DataPoint(
                seq_ix=0,
                step_in_seq=i,
                need_prediction=True,
                state=states[i]
            )
            model.predict(dp)

        # Замер на 20 000 последовательных шагов
        model.hidden_state = None
        model.seq_ix = None

        start = time.perf_counter()

        for i in range(100,20000):
            dp = DataPoint(
                seq_ix=0,
                step_in_seq=i,
                need_prediction=True,
                state=states[i],
            )
            pred = model.predict(dp)

        elapsed = time.perf_counter() - start
        all_time += elapsed
        print(f"Время на 20 000 шагов: {elapsed:.2f} сек")
        print(f"Среднее время на шаг: {elapsed / 20_000 * 1000:.3f} мс")
        print(f"Оценка на 100 последовательностей: {elapsed * 100:.1f} сек")
    print(f"Время на 10 штук :{all_time}")

if __name__ == "__main__":
    main()