import numpy as np
from pathlib import Path
import argparse
import pickle


def prepare_dataset(data_dir : Path , val_ratio : float = 0.1) -> None :
    input_path = data_dir.joinpath("input.txt")

    if not 0.0 < val_ratio < 1.0 :
        raise ValueError("Value of validation is split is invalid")

    if not input_path.is_file() :
        raise FileNotFoundError(f"{input_path} File does not exist.")

    with open(input_path , mode='r',encoding='UTF-8') as f:
        data = f.read()

    vocabulary = sorted(set(data))
    vocab_size = len(vocabulary)
    print(vocab_size)

    if vocab_size > 65535 :
        raise ValueError("Vocabulary size is too large keep it below 65635. ")

    stoi = {ch:i for i,ch in enumerate(vocabulary)}
    itos = {i:ch for i,ch in enumerate(vocabulary)}

    def encode(s) :
        return [stoi[ch] for ch in s]
    print(encode(data[:20]))

    def decode(l) :
        return ''.join([itos[i] for i in l])
    print(decode(encode(data[:20])))
    assert decode(encode(data[:20])) == data[:20]
    data_len = len(data)
    print(data_len)

    split = int((1-val_ratio) * data_len)
    train_data_encoded = np.array(encode(data[:split]) ,dtype=np.uint16)
    val_data_encoded = np.array(encode(data[split:]),dtype=np.uint16)

    train_data_encoded.tofile(data_dir.joinpath('train.bin'))
    val_data_encoded.tofile(data_dir.joinpath('val.bin'))

    meta = {
        'vocabulary' : vocabulary,
        'vocab_size' : vocab_size,
        'stoi' : stoi,
        'itos' : itos,
        'tokenizer' : 'char'
    }

    with open(data_dir.joinpath('meta.pkl') , mode='wb') as pkl:
        pickle.dump(meta , pkl)



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir' , type=Path,default = Path('data/shakespeare_char'))
    parser.add_argument('--val_ratio' , type=float , default=0.1)
    args = parser.parse_args()

    prepare_dataset(args.data_dir , args.val_ratio)

if __name__ == '__main__' :
    main()
