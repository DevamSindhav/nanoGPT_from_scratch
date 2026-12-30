import math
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

#helper function to implement learning rate decay
def get_lr(step : int ,config : TrainConfig) -> float :

    if config.decay_lr :
        if step < config.warmup_iter :
            return config.max_lr * ((step + 1) / config.warmup_iter)

        r = (step - config.warmup_iter) / max(1 , config.max_iterations - config.warmup_iter)
        c = 0.5 * (1 + math.cos(math.pi * r))

        return config.min_lr + (c * (config.max_lr - config.min_lr))

    return config.max_lr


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

        device_type = torch.device(resolve_device(config.device)).type

        dtype = torch.bfloat16 if device_type == 'cuda' and torch.cuda.is_bf16_supported() else torch.float16

        enabled = (device_type == 'cuda')

        with torch.amp.autocast(device_type=device_type , dtype=dtype , enabled=enabled) :
            #for same precision and speed as training.
            _,loss_train = model(x_train,y_train)
            _,loss_val = model(x_val , y_val)

        sum_train += loss_train.item()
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

    optimizer = torch.optim.AdamW(model.parameters(),lr = config.max_lr)

    device_type = torch.device(config.device).type
    dtype = torch.bfloat16 if device_type == 'cuda' and torch.cuda.is_bf16_supported() else torch.float16
    #scaler for automatic mixed precision training
    #enabled ensures it only activates when training on gpu i.e. cuda
    #enable gradsacler only when on cuda and dtype is float16
    # if we are on cpu or bfloat16 we don't need scaler as bfloat16 will not require scaling
    #as bfloat16 is roughly same range as fp31
    scaler = torch.amp.GradScaler(enabled=( device_type== 'cuda' and dtype == torch.float16))

    # counter
    t0 = time.perf_counter()

    best_val_loss = float('inf')
    #training loop
    for step in range(config.max_iterations) :
        lr = get_lr(step , config)
        for param_groups in optimizer.param_groups : param_groups['lr'] = lr

        #load data
        x,y =\
            get_batch_data(config.data_dir , batch_size=config.batch_size ,
                       block_size=config.model_config.block_size , device=config.device)

        #only enable amp when we have cuda device.
        with torch.amp.autocast(device_type=device_type, dtype=dtype ,enabled=( device_type== 'cuda')) :
            #above will take care of all the casting needed depending on operations
            #will use fp16 when possible and fp32 otherwise.
            #calculate logits
            logits,loss = model(x,y)

        #clear previous gradient
        #set_to_none True means directly assigns None to the grad
        # rather tan manually saving zero in all of them
        optimizer.zero_grad(set_to_none=True)

        #calculate gradient
        #first scale and then perform backward() i.e. grad calculation in fp16.
        scaler.scale(loss).backward()

        # unscale the grads
        scaler.unscale_(optimizer)

        #gradient clipping
        #protects from sudden gradient spike that may disturb
        #the learning and better generalization
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)

        #update weights
        scaler.step(optimizer)

        #update the scaler as needed for dynamic grad scaling
        scaler.update()

        #evaluation of train and val loss
        if step % config.eval_interval == 0 or step == config.max_iterations - 1:
            train_loss ,val_loss = eval_loss(model=model , config = config)

            print(f'{step} iteration Training loss : {train_loss} |', end=" ")
            print(f'Validation loss : {val_loss}')
            print(f'learning rate : {lr :.4}')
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
                    #tokenizer used
                    'tokenizer' : meta.get('tokenizer'),
                    #model configs
                    'model_config_dict' : asdict(config.model_config),
                    #iteration at which the model was saved
                    'iter_num' : step+1,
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