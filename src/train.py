import time
import argparse
import pickle
import importlib

from dataclasses import replace,asdict

import torch
from config.base import TrainConfig
from src.model import GPTConfig,GPTModel
from src.dataset import get_batch_data

def load_config(name : str) -> TrainConfig:

    if '.' not in name : name = f'config.{name}'

    module = importlib.import_module(name)

    cfg = getattr(module , 'config' , None)

    if not isinstance(cfg , TrainConfig) :
        raise TypeError("Config object of not valid type.")

    return cfg

def resolve_device(device : str) -> str :

    if device == 'auto' :
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    return device

@torch.no_grad()
def eval_loss(model : GPTModel , config : TrainConfig)->tuple[float,float] :
    model.eval()
    sum_train = 0
    sum_val = 0
    for i in range(config.eval_iterations) :
        x_train, y_train = \
            get_batch_data(config.data_dir, batch_size=config.batch_size,
                           block_size=config.model_config.block_size, device=config.device)
        x_val, y_val = \
            get_batch_data(config.data_dir, batch_size=config.batch_size,
                           block_size=config.model_config.block_size, split='val', device=config.device)

        _,loss_train = model(x_train,y_train)
        sum_train += loss_train.item()

        _,loss_val = model(x_val , y_val)
        sum_val += loss_val.item()

    train_loss = sum_train / config.eval_iterations
    val_loss = sum_val / config.eval_iterations
    model.train()

    return train_loss,val_loss

def train(config : TrainConfig) -> None :
    #Configuration setup and resolving some parameters
    torch.manual_seed(config.seed)
    config.device = resolve_device(config.device)
    if config.device.startswith('cuda') : torch.cuda.manual_seed(config.seed)
    # no need to worry  abt warning we typecast data_dir to Path in post_init.
    config.out_dir.mkdir(parents=True,exist_ok=True)

    meta_path = config.data_dir.joinpath('meta.pkl')
    with open(meta_path , mode='rb') as f:
        meta = pickle.load(f)
    config.model_config = replace(config.model_config ,vocab_size=meta['vocab_size'] )

    #model training
    model = GPTModel(config.model_config).to(device=config.device)

    optimizer = torch.optim.AdamW(model.parameters(),lr = config.learning_rate)

    # counter
    t0 = time.perf_counter()

    best_val_loss = float('inf')
    #training loop
    for i in range(config.max_iterations) :

        #load data
        x,y =\
            get_batch_data(config.data_dir , batch_size=config.batch_size ,
                       block_size=config.model_config.block_size , device=config.device)

        #calculate logits
        logits,loss = model(x,y)

        #clear previous gradient
        #set_to_none True means directly assigns None to the grad
        # rather tan manually saving zero in all of them
        optimizer.zero_grad(set_to_none=True)

        #calculate gradient
        loss.backward()

        #gradient clipping
        #protects from sudden gradient spike that may disturb
        #the learning and better generalization
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)

        #update weights
        optimizer.step()

        #evaluation of train and val loss
        if i % config.eval_interval == 0 or i == config.max_iterations - 1:
            train_loss ,val_loss = eval_loss(model=model , config = config)

            print(f'{i} iteration Training loss : {train_loss} |', end=" ")
            print(f'Validation loss : {val_loss}')
            print(time.perf_counter() - t0 ,' sec', end='\n\n')

            t0 = time.perf_counter()

            #save the model if validation loss decreases from best seen so far
            if val_loss < best_val_loss :
                best_val_loss = val_loss

                checkpoint = {
                    #models state is saved
                    'model_state_dict' : model.state_dict(),
                    #optimizers state to resume training from same model
                    'optimizer_state_dict' : optimizer.state_dict(),
                    #model configs
                    'model_config_dict' : asdict(config.model_config),
                    #iteration at which the model was saved
                    'iter_num' : i+1,
                    #best val observed till this iteration
                    'best_val_loss' : best_val_loss,
                    #dir from which we took data
                    'data_dir' : str(config.data_dir)
                }
                # save check point
                torch.save(checkpoint, config.out_dir.joinpath('ckpt.pt'))

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument('--config' , default='config.shakespeare_debug')
    args = parser.parse_args()

    #load appropriate config
    config = load_config(args.config)

    #start training
    train(config=config)

if __name__ == '__main__':
    main()