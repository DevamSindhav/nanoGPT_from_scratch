import numpy as np
from pathlib import Path
import argparse
import pickle

from src.tokenizers import CharTokenizer,BaseTokenizer,ByteTokenizer

def prepare_dataset( tokenizer : BaseTokenizer , data_dir : Path , val_ratio : float = 0.1 ) -> None :
    input_path = data_dir.joinpath("input.txt")

    if not 0.0 < val_ratio < 1.0 :
        raise ValueError("Value of validation split is invalid")

    if not input_path.is_file() :
        raise FileNotFoundError(f"{input_path} File does not exist.")

    with open(input_path , mode='r',encoding='UTF-8') as f:
        data = f.read()

    if isinstance(tokenizer, CharTokenizer) :
        tokenizer.set_vocabulary(data)
    vocab_size = tokenizer.vocab_size
    print(vocab_size)



    print(tokenizer.encode(data[:20]))


    print(tokenizer.decode(tokenizer.encode(data[:20])))
    assert tokenizer.decode(tokenizer.encode(data[:20])) == data[:20]
    data_len = len(data)
    print(data_len)

    split = int((1-val_ratio) * data_len)
    train_data_encoded = np.array(tokenizer.encode(data[:split]) ,dtype=np.uint16)
    val_data_encoded = np.array(tokenizer.encode(data[split:]),dtype=np.uint16)

    train_data_encoded.tofile(data_dir.joinpath('train.bin'))
    val_data_encoded.tofile(data_dir.joinpath('val.bin'))

    meta = tokenizer.to_meta()

    with open(data_dir.joinpath('meta.pkl') , mode='wb') as pkl:
        pickle.dump(meta , pkl)



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir' , type=Path,default = Path('data/shakespeare_char'))
    parser.add_argument('--val_ratio' , type=float , default=0.1)
    parser.add_argument('--tokenizer' , choices=('byte' , 'char') , type = str , default= 'char')

    args = parser.parse_args()

    tokenizer = CharTokenizer() if args.tokenizer == 'char' else ByteTokenizer()
    prepare_dataset(tokenizer = tokenizer , data_dir=args.data_dir , val_ratio=args.val_ratio , )

if __name__ == '__main__' :
    main()