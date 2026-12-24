from config.base import TrainConfig
from src.model import GPTConfig
#the scaled parameters are already set as default
config = TrainConfig(model_config=GPTConfig())
