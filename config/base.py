from dataclasses import dataclass
from src.model import GPTConfig
from pathlib import Path

@dataclass
class TrainConfig :
    model_config : GPTConfig
    data_dir : Path | str = Path('data/shakespeare_char')
    out_dir : Path | str = Path('out/shakespeare_char')
    max_iterations : int = 7000
    eval_interval : int = 500
    eval_iterations : int = 100
    batch_size : int = 32
    seed : int = 1337
    device : str = 'auto'
    grad_clip: float = 1.0
    #learning rate decay params
    decay_lr : bool = True
    max_lr : float = 6e-4 #max_lr
    min_lr : float = 6e-5 #standard is max_lr/10
    warmup_iter : int = 200


    def __post_init__(self):
        if self.max_iterations <=0 :
            raise ValueError('max_iterations invalid')
        if self.eval_interval <=0 :
            raise ValueError('eval_interval invalid')
        if self.eval_iterations <=0 :
            raise ValueError('eval_iterations invalid')
        if self.max_lr <=0 :
            raise ValueError('learning_rate invalid')
        if self.batch_size <=0 :
            raise ValueError('batch_size invalid')
        if self.grad_clip <= 0 :
            raise ValueError('grad_clip invalid')
        if not 0<=self.min_lr <=self.max_lr :
            raise ValueError('Invalid minimum learning rate parameter')
        if not 0 <=self.warmup_iter < self.max_iterations :
            raise ValueError('Invalid warmup iteration parameter')

        self.data_dir = Path(self.data_dir)
        self.out_dir = Path(self.out_dir)
