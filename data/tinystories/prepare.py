import pickle
import argparse
from pathlib import Path


from src.tokenizers import ByteTokenizer,BaseTokenizer
import numpy as np


def encode_file_to_bin(in_path, out_path, tokenizer , chunk_size = 4 * 1024 * 1024):
    tokens_w = 0
    byte_w = 0
    with open(in_path , encoding='UTF-8' , mode = 'r') as in_f , open(out_path , mode='wb') as out_f:
        line = in_f.readline()
        while line :
            lines = []
            curr_size = 0
            while line and curr_size < chunk_size :
                lines.append(line)
                curr_size += len(line)
                line = in_f.readline()
            data = ''.join(lines)
            encoded_data = np.array(tokenizer.encode(data),dtype = np.uint16)
            tokens_w += len(encoded_data)
            byte_w += len(data.encode('utf-8'))
            encoded_data.tofile(out_f)

    return tokens_w , byte_w


def prepare_dataset(data_dir : Path , tokenizer : BaseTokenizer) :

    train_in_path = data_dir.joinpath('train.txt')
    val_in_path = data_dir.joinpath('val.txt')

    out_dir = data_dir/f'tinystories_{tokenizer.name}'
    out_dir.mkdir(parents=True, exist_ok=True)

    train_out_path = out_dir.joinpath('train.bin')
    val_out_path = out_dir.joinpath('val.bin')

    train_token , train_bytes = encode_file_to_bin(in_path = train_in_path , out_path = train_out_path, tokenizer=tokenizer)
    val_token , val_bytes = encode_file_to_bin(in_path=val_in_path, out_path=val_out_path, tokenizer=tokenizer)

    meta = tokenizer.to_meta()

    meta['train_tokens'] = train_token
    meta['val_tokens'] = val_token
    meta['train_bytes'] = train_bytes
    meta['val_bytes'] = val_bytes


    with open(out_dir.joinpath('meta.pkl'), mode = 'wb' ) as f:
        pickle.dump(meta , f)

def main() :

    parser = argparse.ArgumentParser()

    parser.add_argument('--data_dir' , type = Path ,default = Path('data/tinystories'))
    parser.add_argument('--tokenizer' , type = str , default = 'byte')


    args = parser.parse_args()

    # temp
    if args.tokenizer != 'byte' :
        raise ValueError("Invalid tokenizer")

    tokenizer = ByteTokenizer()

    prepare_dataset(data_dir = args.data_dir , tokenizer = tokenizer)

if __name__ == '__main__': main()