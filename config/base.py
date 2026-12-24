from dataclasses import dataclass
from src.model import GPTConfig
from pathlib import Path

@dataclass
class TrainConfig :
    model_config : GPTConfig
    data_dir : Path | str = Path('data/shakespeare_char')
    out_dir : Path | str = Path('out/shakespeare_char')
    max_iterations : int = 10000
    eval_interval : int = 1000
    eval_iterations : int = 100
    learning_rate : float = 1e-4
    batch_size : int = 32
    seed : int = 1337
    device : str = 'auto'
    grad_clip: float = 1.0


    def __post_init__(self):
        if self.max_iterations <=0 :
            raise ValueError('max_iterations invalid')
        if self.eval_interval <=0 :
            raise ValueError('eval_interval invalid')
        if self.eval_iterations <=0 :
            raise ValueError('eval_iterations invalid')
        if self.learning_rate <=0 :
            raise ValueError('learning_rate invalid')
        if self.batch_size <=0 :
            raise ValueError('batch_size invalid')
        if self.grad_clip <= 0 :
            raise ValueError('grad_clip invalid')

        self.data_dir = Path(self.data_dir)
        self.out_dir = Path(self.out_dir)
