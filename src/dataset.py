import os
import numpy as np
import torch

main_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(main_dir , 'data')

#reading data from the file input x and target y
#here both are of order (B,T)
#B is batch size
#T is max context length i.e. no of max tokens in an independent seq.
def get_batch(batch_size , block_size, split:str = 'train' , device:str='cuda' if torch.cuda.is_available() else 'cpu'):

    data = np.memmap(os.path.join(PATH , 'train.bin') , dtype=np.uint16 , mode='r') \
                if split=='train' \
                else np.memmap(os.path.join(PATH , 'val.bin') , dtype=np.uint16 , mode='r')

    ix = torch.randint(len(data) - block_size, (batch_size,)) #(B)

    x = []
    y = []

    for i in ix:
        x.append(torch.from_numpy(data[i.item() : i.item()+block_size].astype(np.int64)))
        y.append(torch.from_numpy(data[i.item()+1: i.item()+1+block_size].astype(np.int64)))

    x = torch.stack(x , dim=0)
    y = torch.stack(y , dim=0) #both (B,T)


    x = x.to(device=device)
    y = y.to(device=device)

    return x,y
