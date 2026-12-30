from config.base import TrainConfig
from pathlib import Path

from src.model import GPTConfig

config = TrainConfig(
    model_config=GPTConfig(dropout=0.0),
    data_dir= Path('data/tinystories/tinystories_byte'),
    out_dir= Path('out/tinystories/tinystories_byte'),
    batch_size=64,
    max_iterations= 20000,
    warmup_iter=400
)