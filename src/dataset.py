import torch
from pathlib import Path
import numpy as np

def get_batch_data(data_dir : Path | str , batch_size : int , block_size : int , split : str = 'train' , device = 'cpu') -> tuple[torch.Tensor , torch.Tensor] :
    if split not in ('train' , 'val') :
        raise ValueError('Split parameter not valid')

    device = torch.device(device)

    if device.type not in ('cpu' , 'cuda') :
        raise ValueError('Device parameter not valid')

    input_file = 'train.bin' if split == 'train' else 'val.bin'

    data_dir = Path(data_dir)
    input_path = data_dir.joinpath(input_file)

    if not input_path.is_file() :
        raise FileNotFoundError(f'{input_path} not a file.')

    data = np.memmap(input_path , dtype=np.uint16 , mode = 'r')

    if len(data) <= block_size :
        raise ValueError('Block size parameter not valid')

    x = []
    y = []

    #generates random indexes for B batches
    idx = torch.randint(len(data) - block_size , (batch_size,))

    for i in idx:
        x.append(torch.from_numpy(data[i : i+block_size].astype(dtype=np.int64)))
        y.append(torch.from_numpy(data[i+1 : i+1+block_size].astype(dtype=np.int64)))

    x = torch.stack(x , dim=0)
    y = torch.stack(y , dim = 0) # both becomes (B,T)
    x = x.to(device = device)
    y = y.to(device = device)

    return x,y

if __name__ == '__main__' :

    x,y = get_batch_data(Path('data/shakespeare_char') , batch_size=2 , block_size=8)
    print(x)
    print(y)

