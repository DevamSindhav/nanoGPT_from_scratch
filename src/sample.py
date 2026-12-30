import argparse
import pickle
import torch
from pathlib import Path
from src.model import GPTModel,GPTConfig
from src.tokenizers import load_tokenizer,BaseTokenizer


def resolve_device(device : str) -> str :

    if device == 'auto' :
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    return device

def load_checkpoint(ckpt_path : Path | str, device : str) :
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.is_file() :
        raise FileNotFoundError(f"{ckpt_path} is not a file.")

    return torch.load(ckpt_path , map_location=device , weights_only=True)

def load_tokenizer_from_meta(data_dir : Path | str) -> BaseTokenizer :

    with open(Path(data_dir)/'meta.pkl' , mode='rb') as f:
        meta = pickle.load(f)

    return load_tokenizer(meta=meta)

def rebuild_model(ckpt : dict  , device : str) -> GPTModel:
    # ** unpacks dic in separate ke value pair
    model_config = GPTConfig(**ckpt['model_config_dict'])

    #makes a model with same architecture
    model = GPTModel(model_config).to(device=device)

    # now load the weights saved
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    return model

def sample(ckpt_path : Path | str ,prompt:str = '' ,temperature : float = 1.0, top_k : int | None = None, num_sample : int = 1 , max_tokens : int = 300 ,device :str = 'auto' ) :
    if temperature <= 0 :
        raise ValueError("Invalid temperature value.")
    if top_k is not None and top_k <= 0 :
        raise ValueError("Invalid top_k value.")

    device = resolve_device(device)
    ckpt_path = Path(ckpt_path)
    ckpt_path = ckpt_path/'ckpt.pt' if ckpt_path.is_dir() else ckpt_path
    ckpt = load_checkpoint( ckpt_path, device)

    model = rebuild_model(ckpt, device)
    print(f"Trainable Parameters : " , sum(p.numel() for p in model.parameters()))

    tokenizer = load_tokenizer_from_meta(Path(ckpt['data_dir']))

    prompt_ids = (
        torch.tensor(tokenizer.encode('\n'),dtype=torch.long,device=device).unsqueeze(0)) \
        if prompt == '\n' or prompt == ''\
        else torch.tensor(tokenizer.encode(prompt),dtype=torch.long,device=device).unsqueeze(0) #(1,T_prompt)

    for i in range(num_sample) :

        out = model.generate(inx=prompt_ids , temperature=temperature , top_k=top_k , max_tokens=max_tokens)
        print(tokenizer.decode(out[0].tolist()))

        print('-'*10)

def main() :
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt_path' , default = Path('out/shakespeare_char') , type=Path)
    parser.add_argument('--device' , default='auto')
    parser.add_argument('--max_tokens' , default=500 , type=int)
    parser.add_argument('--num_samples',default=1 , type = int)
    parser.add_argument('--prompt' , default='\n')
    parser.add_argument('--temperature', default=1.0 , type=float)
    parser.add_argument('--top_k', default=None, type=int)

    args = parser.parse_args()

    sample(ckpt_path=Path(args.ckpt_path),prompt=args.prompt,temperature=args.temperature , top_k=args.top_k,device=args.device,max_tokens=args.max_tokens,num_sample=args.num_samples)

if __name__ == '__main__' :
    main()