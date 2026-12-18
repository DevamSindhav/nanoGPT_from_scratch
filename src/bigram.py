import os
import pickle
import torch
import torch.nn as nn
from torch.nn import functional as F
import dataset



# a simple bigram model
class BigramModel(nn.Module) :

    def __init__(self , vocab_size):

        super().__init__()

        # create the Embeddings of 65 * 65
        #each char have their initial embeddings provided randomly
        self.token_embedding_table = nn.Embedding(vocab_size , vocab_size) #(65,65)

    #main function that runs and provides the logits
    def forward(self , idx , target=None):

        logits = self.token_embedding_table(idx) #provides (B,T,C) tensor

        if target is None:
            loss=None
        else:
            #convert logits in (B*T,C)
            B,T,C = logits.shape
            logits = logits.view(B*T,C)

            #convert target to (B*T) to match
            target = target.view(B * T)

            loss = F.cross_entropy(logits,target)

        return logits , loss

    #defining a general function that generates the tokens from given input idx

    @torch.no_grad()
    #tells to not build the autograd graph during the prediction
    def generate(self,idx,max_tokens = 100):
        #idx is of (B,T) i.e. it can be already known means its kinda like an input prompt
        for _ in range(max_tokens) :
            logits , _ = self(idx) #(B,T,C) #call forward for the logits odd current idx

            logits = logits[: , -1 , :] #becomes (B,C)
                                      # focus only on the last token in a seq
                                      #because we only want prediction based on the last one

            #convert the logits to probabilities using the softmax
            #because the stored logits are unnormalized
            #we convert them to interval[0,1]
            probs = F.softmax(logits , dim=-1) #(B,C)

            #generate next sample based on PDF of the last token in the given seq
            #generates one token for each B no of sequence i.e. B tokens generated
            idx_next = torch.multinomial(probs , num_samples=1)  #(B,1)

            #add new tokens at end of each sequence for each batch
            # new dim will be (B,T+1)
            idx = torch.concat((idx , idx_next ), dim = 1)

        return idx

if __name__ == "__main__" :

    torch.manual_seed(1337)
    with open(os.path.join(dataset.PATH , 'meta.pkl') , mode = 'rb') as f:
        meta = pickle.load(f)

    def decode(l):
        itos =  meta['itos']
        return ''.join([itos[i] for i in l])

    @torch.no_grad()
    def eval_loss(model, iteration):
        # this function calculates training and validation average loss after some iterations
        #set it for evaluation mode
        model.eval()
        sum_train_loss = 0
        sum_val_loss = 0
        for i in range(100):
            #training
            tr_x,tr_y = dataset.get_batch(batch_size,block_size,split='train')
            _ , tr_loss = model(tr_x,tr_y)
            sum_train_loss += tr_loss.item()
            #validation
            val_x, val_y = dataset.get_batch(batch_size, block_size, split='val')
            _ , val_loss = model(val_x,val_y)
            sum_val_loss += val_loss.item()
        #back to model training mode, enable dropout
        model.train()
        print(f"{iteration} iteration : training loss : {sum_train_loss / 100}" , end=" | ")
        print(f"validation loss : {sum_val_loss / 100}")


    vocab_size = meta['vocab_size']
    learning_rate = 1e-2
    batch_size = 32
    block_size = 8
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    iters = 5001

    model = BigramModel(vocab_size=vocab_size).to(device=device)

    print(sum(p.numel() for p in model.parameters()))
    #optimizer object
    optimizer = torch.optim.AdamW(model.parameters() , lr=learning_rate)

    for i  in range(iters):
        x, y = dataset.get_batch(batch_size, block_size, split='train')
        logits , loss = model(x , y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if i % 1000 == 0 :
            eval_loss(model , iteration = i)


    print("Sample text generated : ")
    print("-" * 10)
    context = torch.zeros((1,1) , dtype=torch.long , device=device)
    print(decode(model.generate(idx = context , max_tokens=300)[0].tolist()))