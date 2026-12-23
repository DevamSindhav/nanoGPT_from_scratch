import os
import pickle

import torch
import torch.nn as nn
from torch.nn import functional as F
import dataset


# importing meta.pkl
torch.manual_seed(1337)
with open(os.path.join(dataset.PATH, 'meta.pkl'), mode='rb') as f:
    meta = pickle.load(f)

batch_size = 32  # B
block_size = 8  # T
n_embed = 32  # C
n_head = 4
head_size = n_embed // n_head # for single head attention only.
learning_rate = 1e-3
vocab_size = meta['vocab_size']
device = 'cuda' if torch.cuda.is_available() else 'cpu'
max_iter = 10000
eval_iter = 1000
max_tokens = 300


def decode(l):
    itos = meta['itos']
    return ''.join([itos[i] for i in l])

@torch.no_grad()
def eval_loss(model , iter):
    model.eval()
    sum_train = 0
    sum_val = 0
    for i in range(100):
        x_train , y_train = dataset.get_batch(batch_size,block_size,split='train',device = device)
        _ , loss_train = model(x_train,y_train)
        sum_train += loss_train.item()
        x_val, y_val = dataset.get_batch(batch_size, block_size, split='val', device=device)
        _, loss_val = model(x_val, y_val)
        sum_val += loss_val.item()
    print(f"{iter} iteration : training loss : {sum_train/100}" , end=" | ")
    print(f"validation loss : {sum_val/100}")
    model.train()


class Head(nn.Module):

    def __init__(self , head_size):
        super().__init__()

        self.query = nn.Linear( n_embed, head_size , bias = False )
        self.key = nn.Linear( n_embed, head_size , bias = False)
        self.value = nn.Linear(n_embed, head_size, bias=False)
        self.register_buffer('tril' , torch.tril(torch.ones((block_size,block_size) , device=device)))

    def forward(self , x):
        B,T,C = x.shape
        q = self.query(x) # B,T,C
        k = self.key(x) # B,T,C

        wei = q @ k.transpose(-2,-1) #B,T,C x B,C,T = B,T,T
        wei = wei / (k.shape[-1] **0.5)
        wei = wei.masked_fill(self.tril[:T , :T] == 0 , float('-inf'))
        wei = F.softmax(wei , dim=-1)
        v = self.value(x) #B,T,C
        out = wei @ v #B,T,C
        return out

class Multihead(nn.Module):
    #dividing a channel in multiple heads then concatenating them.
    def __init__(self , n_head , head_size):
        super().__init__()
        self.sah_list = nn.ModuleList([Head(head_size=head_size) for _ in range(n_head)])

    def forward(self , x):
        return torch.cat([h(x) for h in self.sah_list],dim=-1)


class BigramModel(nn.Module):

    def __init__(self):
        super().__init__()
        # define embeddings
        self.token_embedding_table = nn.Embedding(vocab_size , n_embed)
        self.position_embedding_table = nn.Embedding(block_size , n_embed)
        self.sa_heads = Multihead(n_head , head_size)
        self.lm_head = nn.Linear(n_embed , vocab_size)

    def forward(self,x , target = None):
        # x is B,T and n_embed = C
        B,T = x.shape
        token_embed = self.token_embedding_table(x) #B,T,C
        pos_embed = self.position_embedding_table(torch.arange(T ,device=device)) #T,C
        x_embed = token_embed + pos_embed #B,T,C
        head_out = self.sa_heads(x_embed) # B,T,head_size = n_embed
        logits = self.lm_head(head_out) # B,T,vocab_size

        if target is None :
            loss = None

        else :
            B,T,C = logits.shape
            logits = logits.view(B*T , C )
            target = target.view(B*T)
            loss = F.cross_entropy(logits,target)

        return logits,loss

    @torch.no_grad()
    def generate(self, x , max_tokens):

        for _ in range(max_tokens) :

            # can't have token size greater than block_size
            # bcs position embeddings get out of bound
            idx = x[: , -block_size:]

            logits , _ = self(idx) # returns logits no need for the loss

            #look at only the last token logits
            logits = logits[: , -1 , :]     #B,vocab_size

            #converts in probability
            probs = F.softmax(logits , dim=-1)

            x_new = torch.multinomial(probs , num_samples=1) #B,1

            x = torch.concat((x , x_new) , dim = 1) #B,T+1

        return x


#model object
model = BigramModel().to(device=device)
print(f"Trainable parameters : {sum(p.numel() for p in model.parameters())}")
#optimizer
optim = torch.optim.AdamW(model.parameters(),lr=learning_rate)

#training loop
for i in range(max_iter):
    x , y = dataset.get_batch(batch_size, block_size, device=device)
    logits , loss = model(x,y) # B , T ,n_embed and loss

    #clear prev grad
    optim.zero_grad()

    #backward pass
    loss.backward()

    #update weights
    optim.step()

    if (i + 1) % 1000 == 0:
        eval_loss(model , i+1)

print("Generated Text: ")
print("-"*10 , end = "\n")
#generate test
initial_context = torch.zeros((1,1),dtype=torch.long,device=device)

print(decode(model.generate(initial_context , max_tokens = 300)[0].tolist()))