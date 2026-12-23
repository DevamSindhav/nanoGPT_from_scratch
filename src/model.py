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
block_size = 256  # T
n_embed = 384 # C
n_head = 6
head_size = n_embed // n_head
learning_rate = 1e-4
vocab_size = meta['vocab_size']
device = 'cuda' if torch.cuda.is_available() else 'cpu'
max_iter = 10000
eval_iter = 1000
max_tokens = 1000
dropout = 0.2
n_layer = 6 #no of decoder blocks staked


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
        self.dropout = nn.Dropout(p=dropout)

    def forward(self , x):
        B,T,C = x.shape
        q = self.query(x) # B,T,C
        k = self.key(x) # B,T,C

        wei = q @ k.transpose(-2,-1) #B,T,C x B,C,T = B,T,T
        wei = wei / (k.shape[-1] **0.5)
        wei = wei.masked_fill(self.tril[:T , :T] == 0 , float('-inf'))
        wei = F.softmax(wei , dim=-1)
        wei = self.dropout(wei)
        v = self.value(x) #B,T,C
        out = wei @ v #B,T,C
        return out

class Multihead(nn.Module):
    #dividing a channel in multiple heads then concatenating them.
    def __init__(self , n_head , head_size):
        super().__init__()
        self.sah_list = nn.ModuleList([Head(head_size=head_size) for _ in range(n_head)]) #B,T,C
        #Linear projections
        self.proj = nn.Linear(n_embed , n_embed) #B,T,C
        self.dropout = nn.Dropout(dropout)

    def forward(self , x):
        out =  torch.cat([h(x) for h in self.sah_list],dim=-1)
        out = self.proj(out)
        out = self.dropout(out)
        return out #B,T,C

class CausalSelfAttention(nn.Module):

    def __init__(self , n_embed):
        super().__init__()
        self.query = nn.Linear(n_embed,n_embed,bias=False) #B,T,C
        self.key = nn.Linear(n_embed, n_embed,bias=False)
        self.value = nn.Linear(n_embed, n_embed,bias=False)
        self.register_buffer('tril',torch.tril(torch.ones(block_size , block_size).view(1,1,block_size,block_size)))
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(n_embed, n_embed)

    def forward(self , x):
        B,T,C = x.shape
        q = self.query(x) #B,T,C
        q = q.view(B,T,n_head,head_size).transpose(1,2) # q becomes B,n_head,T,head_size

        k = self.key(x)
        k = k.view(B,T,n_head,head_size).transpose(1,2)

        wei = q @ k.transpose(-2,-1) / (k.shape[-1]**0.5) # dim of wei -> B,n_head,T,T
        wei = wei.masked_fill(self.tril[:,:,:T,:T] == 0 , float('-inf'))
        wei = F.softmax(wei , dim=-1)
        wei = self.dropout(wei)

        v = self.value(x)
        v = v.view(B, T, n_head, head_size).transpose(1, 2)
        out = wei @ v
        # out -> B,n_head,T,head_size

        #transpose converts B,n_head,T,head_size -> B,T,n_head,head_size
        #view converts it back to the B,T,C format.
        out = out.transpose(1,2).contiguous().view(B,T,C)

        #calculate projection and then dropout.
        return self.dropout(self.proj(out))

# this is the networks that lets each token look at what it needs
#it lets the model identify the next token better using NN
#Computation within each token
class MultiLayerNN(nn.Module):
    def __init__(self , n_embed):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(n_embed , 4 * n_embed), # B,T,C -> B,T,4*C
            nn.GELU(), #activation function
            # I was using ReLU but in standard it uses GELU?
            # ans:- GELU has a smooth curves and lets us have small negative gradients too.
            # also it solves the dying relu problem where x<0 deactivates the neuron.
            nn.Linear(4 * n_embed , n_embed), #B,T,4*C -> B,T,C #linear projection
            nn.Dropout(p=dropout)
        )

    def forward(self , x):
        return self.mlp(x) #B,T,C

#Below is the one Decoder block architecture

class DecoderBlock(nn.Module):
    def __init__(self , n_embed , n_head):
        super().__init__()
        head_size = n_embed // n_head
        self.sa_head = CausalSelfAttention(n_embed)
        self.mlp = MultiLayerNN(n_embed)
        self.ln_sa = nn.LayerNorm(n_embed) # for normalizing the inputs to attention block
        self.ln_nn = nn.LayerNorm(n_embed) # for normalizing inputs to the MLP

    def forward(self,x):
        #Residual addition in blocks
        x = x + self.sa_head(self.ln_sa(x)) # pre normalization
        x = x + self.mlp(self.ln_nn(x)) #pre normalization
        return x


class GPTModel(nn.Module):

    def __init__(self , n_embed , n_head):
        super().__init__()
        # define embeddings
        self.token_embedding_table = nn.Embedding(vocab_size , n_embed)
        self.position_embedding_table = nn.Embedding(block_size , n_embed)
        self.network = nn.Sequential(
            *[DecoderBlock(n_embed , n_head) for _ in range(n_layer)],
            nn.LayerNorm(n_embed)  # last normalization layer
        )
        self.dropout = nn.Dropout(p=dropout)
        self.lm_head = nn.Linear(n_embed , vocab_size)

    def forward(self,x , target = None):
        # x is B,T and n_embed = C
        B,T = x.shape
        token_embed = self.token_embedding_table(x) #B,T,C
        pos_embed = self.position_embedding_table(torch.arange(T ,device=device)) #T,C
        x_embed = token_embed + pos_embed #B,T,C
        x_embed = self.dropout(x_embed)
        out_network = self.network(x_embed)
        logits = self.lm_head(out_network)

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
        self.eval()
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
        self.train()
        return x


#model object
model = GPTModel(n_embed , n_head).to(device=device)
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

    #Shrinks rare gradient spikes without changing direction
    #Because every weight's gradient is scaled by the exact same scalar,
    # the direction of the update stays 100% identical—only the step
    # length is capped at 1.0 so one weird batch can never fling your 6-layer model off a cliff
    # into a loss spike or NaN
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

    #update weights
    optim.step()

    if (i + 1) % 1000 == 0:
        eval_loss(model , i+1)

print("Generated Text: ")
print("-"*10 , end = "\n")
#generate test
initial_context = torch.zeros((1,1),dtype=torch.long,device=device)

print(decode(model.generate(initial_context , max_tokens = max_tokens)[0].tolist()))