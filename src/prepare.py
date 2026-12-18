import os
import numpy as np
import pickle

#defining paths
main_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(main_dir , 'data' , 'input.txt')
print(PATH)
data_dir = os.path.dirname(PATH)


with open(PATH , 'r' , encoding='UTF-8') as f :
    data = f.read()

#identifying the vocabulary , its length
vocabulary = sorted(list(set(data)))
vocab_size = len(vocabulary)
print("vocab_size = " ,vocab_size)

#making a mapping of a char to int and int to char
#a very simple mapping directly to index 0 to 64 here as 65 is vocab size
stoi = {ch : i  for i,ch in enumerate(vocabulary)}
itos = {i : ch for i,ch in enumerate(vocabulary)}

#for encoding decoding according to mapping
def encode(s):
    return [stoi[c] for c in s]

def decode(l):
    return ''.join([itos[i] for i in l])

#split in train and validation dataset
data_len = len(data)
train = data[:int(0.9*data_len)]
val = data[int(0.9*data_len) : data_len]

print("train_data = ", len(train) )

#encoding them
train_encoded = np.array(encode(train),dtype=np.uint16)
val_encoded = np.array(encode(val),dtype=np.uint16)

#store the encoded data to a file
train_encoded.tofile(os.path.join(data_dir,'train.bin'))
val_encoded.tofile(os.path.join(data_dir,'val.bin'))

meta = {
    'vocab_size' : vocab_size,
    'stoi' : stoi,
    'itos' : itos
}

with open(os.path.join(data_dir,'meta.pkl') , 'wb') as f :
    pickle.dump(meta,f)

print(decode(encode("hello hii")))