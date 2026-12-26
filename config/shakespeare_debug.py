from config.base import TrainConfig
from src.model import GPTConfig

config = TrainConfig(
    model_config=GPTConfig(
        n_layer=2,
        n_head=4,
        n_embed=256,
        block_size=64
    ),
    max_iterations = 10,
    warmup_iter=2,
    eval_interval=1,
    eval_iterations=1,
    out_dir='out/shakespeare_debug'
)