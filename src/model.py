import torch
import torch.nn as nn
from torch.nn import functional as F
from dataclasses import dataclass

@dataclass()
class GPTConfig:
    vocab_size: int = 65
    block_size : int = 256
    n_layer : int = 6
    n_head : int = 6
    n_embed : int = 384
    bias : bool = False
    dropout : float = 0.2

    def __post_init__(self):
        if self.n_embed % self.n_head != 0 :
            raise ValueError('n_embed is not dividable by n_head.')

        if not 0 <= self.dropout < 1.0 :
            raise ValueError('Dropout parameter not valid.')

class CausalSelfAttention(nn.Module):

    def __init__(self , config : GPTConfig):
        super().__init__()

        #parameter initialization
        self.vocab_size = config.vocab_size
        self.block_size = config.block_size
        self.n_head = config.n_head
        self.n_embed = config.n_embed
        self.head_size = self.n_embed // self.n_head
        self.bias = config.bias
        self.dropout = config.dropout

        #layers
        self.query = nn.Linear(self.n_embed , self.n_embed,bias = self.bias)
        self.key = nn.Linear(self.n_embed, self.n_embed, bias=self.bias)
        self.value = nn.Linear(self.n_embed, self.n_embed, bias=self.bias) # all three outputs are B,T,C

        #B,n_head,T,T
        #NOT NEEDED if we use scaled dot product attention
        #self.register_buffer('tril' , torch.tril(torch.ones((self.block_size , self.block_size)).view(1,1,self.block_size,self.block_size)))

        self.dropout_obj = nn.Dropout(p = self.dropout)

        self.proj = nn.Linear(self.n_embed , self.n_embed , bias=self.bias)

    def forward(self,inx : torch.Tensor) -> torch.Tensor :
        B,T,C= inx.shape

        #take a B,T,C and conver it to B,n_head,T,head_Size
        q = self.query(inx).view(B , T , self.n_head , self.head_size).transpose(1,2)

        k = self.key(inx).view(B,T,self.n_head , self.head_size).transpose(1,2)

        v = self.value(inx).view(B, T, self.n_head, self.head_size).transpose(1, 2)

        #weight calculations
        # wei = (q @ k.transpose(-2,-1)) #result -> B,n_head,T,T
        #scale
        # wei = wei / (k.shape[-1] ** 0.5)
        #
        # #causal mask
        # wei = wei.masked_fill(self.tril[:,:,:T,:T] == 0 , float('-inf'))
        #
        # wei = F.softmax(wei , dim = -1)
        #
        # #dropouts
        # wei = self.dropout_obj(wei) # B,n_head,T,T
        #
        # out = wei @ v # result-> B,n_head,T,head_Size

        #above whole can be replaced using scaled_dot_product_attention

        #this helps to use dedicated pieces of hardware in GPU for the attention calculation.

        #dropout_p use only when training else assign it 0.0
        out = F.scaled_dot_product_attention(q,k,v,attn_mask=None,dropout_p=self.dropout if self.training else 0.0,is_causal=True)

        out = out.transpose(1,2) #result -> B,T,n_head,head_size

        out = out.contiguous().view(B,T,C) #result -> B,T,C

        #Linear projections
        out = self.proj(out)

        return self.dropout_obj(out)

class MultiLayerNN(nn.Module) :

    def __init__(self, config : GPTConfig):
        super().__init__()
        #parameter initialization
        self.n_embed = config.n_embed
        self.dropout = config.dropout
        self.bias = config.bias

        #Neural network
        self.mlp = nn.Sequential(
            nn.Linear(self.n_embed , 4 * self.n_embed,bias=self.bias),
            nn.GELU(), #activation function
            # I was using ReLU but in standard it uses GELU?
            # ans:- GELU has a smooth curves and lets us have small negative gradients too.
            # also it solves the dying relu problem where x<0 deactivates the neuron.
            nn.Linear(4 * self.n_embed , self.n_embed , bias=self.bias),
            nn.Dropout(p = self.dropout)
        )

    def forward(self,inx : torch.Tensor) -> torch.Tensor:
        return self.mlp(inx) #result -> B,T,C


class DecoderBlock(nn.Module) :

    def __init__(self,config : GPTConfig):
        super().__init__()

        self.n_embed = config.n_embed
        self.bias = config.bias

        # Single decoder block architecture
        self.ln_sa = nn.LayerNorm(self.n_embed,bias=self.bias)
        self.sa_block = CausalSelfAttention(config)
        self.ln_mlp = nn.LayerNorm(self.n_embed,bias=self.bias)
        self.mlp_block = MultiLayerNN(config)


    def forward(self,inx : torch.Tensor) -> torch.Tensor:

        # residual + pre-norm self attention output
        inx = inx + self.sa_block(self.ln_sa(inx))
        #residual + pre-norm MLNN output
        out = inx + self.mlp_block(self.ln_mlp(inx))

        return out

class GPTModel(nn.Module) :

    def __init__(self , config : GPTConfig):
        super().__init__()

        self.n_layer = config.n_layer
        self.vocab_size = config.vocab_size
        self.block_size = config.block_size
        self.n_embed = config.n_embed
        self.dropout = config.dropout
        self.bias = config.bias

        #Embeddings
        self.token_embedding_table = nn.Embedding(self.vocab_size , self.n_embed)
        self.position_embedding_table = nn.Embedding(self.block_size , self.n_embed)

        #Whole Network architecture
        self.network = nn.Sequential(
            nn.Dropout(p=self.dropout), #initial Dropout for embeddings

            *[DecoderBlock(config) for _ in range(self.n_layer)], #network

            nn.LayerNorm(self.n_embed, bias=self.bias), #final normalization
        )
        #Keep it outside whole network for optimization such as,
        #1. weight tying
        #2. last token logits processing for generation
        self.lm_head = nn.Linear(self.n_embed , self.vocab_size , bias=False) #lm_head
        #bias must be always false

        #Weight tying :
        #why use two dictionary for translation
        self.token_embedding_table.weight = self.lm_head.weight

        self.config = config

    def forward(self,inx : torch.Tensor , target : torch.Tensor | None = None) -> tuple[torch.Tensor , torch.Tensor | None]:
        #inx -> (B,T)
        #inx_embed -> (B,T,C) C is n_embed
        B,T = inx.shape

        if T > self.block_size :
            raise ValueError('Block size is not valid')

        token_embedding = self.token_embedding_table(inx)
        position_embedding = self.position_embedding_table(torch.arange(T,device=inx.device))

        inx_embed = token_embedding + position_embedding
        out_network = self.network(inx_embed)

        if target is None :
            #here bcs there is no target we only need last logits to calculate the next token
            #so why bother processing whole dimension across all T
            #only last token of all B is enough
            logits = self.lm_head(out_network[: , [-1] , :]) # B,1,C
            loss = None

        else :
            #Here we need all logits for loss calculation so give whole B,T,C
            logits = self.lm_head(out_network)
            B,T,V = logits.shape
            logits_temp = logits.view(B*T,V)
            target = target.view(B*T)

            loss = F.cross_entropy(logits_temp,target)

        return logits , loss

    @torch.no_grad()
    def generate(self,inx : torch.Tensor,temperature : float = 1.0 ,top_k : int | None = None, max_tokens : int = 1000):
        self.eval()
        for i in range(max_tokens):
            # ip should not be greater than block_size
            #bcs position embedding table will throw error if the
            # ip is greater than context block size
            inx_con = inx[: , -self.block_size:]

            logits,_ = self(inx_con)

            #only last logits for predicting the next token
            logits = logits[: , -1 , :]

            # temperature : if temp is less than 1 then it creates spikes around more probable tokens
            # i.e. widens the gap between the more probable and less probable tokens
            logits = logits / temperature

            #top_k: look at the top K most likely tokens only  and sample from them only.
            if top_k is not None :
                v,_ = torch.topk(logits , min(top_k , logits.size(-1)))
                logits[logits < v[: , [-1]]] = float('-inf')

            #converting logits to probabilities

            probabilities = F.softmax(logits ,dim=-1)

            #new generated tokens through random sampling
            inx_new = torch.multinomial(probabilities , num_samples=1) #(B,1)

            inx = torch.concat((inx,inx_new) , dim=1) #(B,T+1)

        self.train()

        return inx

if __name__ == '__main__' :

    model = GPTModel(GPTConfig())

    print(f'Trainable parameters : {sum(p.numel() for p in model.parameters())}')
    print(model.token_embedding_table.weight is model.lm_head.weight)

    print(model.generate(torch.tensor([[0]],dtype=torch.long) , max_tokens=15))