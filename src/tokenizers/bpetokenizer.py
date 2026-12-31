from typing import Self

from .basetokenizer import BaseTokenizer

class BPETokenizer(BaseTokenizer):

    def __init__(self , merge : dict | None = None,vocab : dict | None = None ,vocab_len: int = 4096):
        super().__init__()

        if vocab_len < 256:
            raise ValueError("vocab_len must be >= 256")

        self.merge : dict = {} if merge is None else merge
        self.vocab_len = vocab_len
        if vocab is None:
            self.vocabulary = {idx: bytes([idx]) for idx in range(256)}
            for (p0, p1), idx in sorted(self.merge.items(), key=lambda x: x[1]):
                self.vocabulary[idx] = self.vocabulary[p0] + self.vocabulary[p1]
        else:
            self.vocabulary = vocab

    @property
    def name(self) -> str:
        return 'bpe'

    @property
    def vocab_size(self) -> int:
        return self.vocab_len

    @classmethod
    #helper method to train tokenizer
    def get_stats(cls, ids : list[int]) -> dict:
        #(int,int) -> int
        #measures frequency of each pair in text
        count = {}
        for pair in zip(ids , ids[1:]) :
            count[pair] = count.get(pair , 0) + 1
        return count

    @classmethod
    #helper method to replace pairs with the appropriate pair
    def merge_ids(cls , ids : list[int], pair : tuple[int,int], idx : int) -> list[int] :
        i = 0
        new_ids = []
        n = len(ids)
        while i < n:
            if i < n - 1 and ((ids[i],ids[i+1]) == pair) :
                new_ids.append(idx)
                i += 2
            else :
                new_ids.append(ids[i])
                i += 1

        return new_ids

    #sets the merge dictionary containing merge pairs
    def train_tokenizer(self , data : str):
        ids = list(map(int, data.encode('UTF-8')))  # convert data to list off ints
        # if len(count) < self.vocab_size - 256 :
        #     raise ValueError("Not enough data to reach desired vocabulary size.")

        #for training a pretrained model reset this if they exist. just a safety check.
        self.merge = {}
        self.vocabulary = {idx: bytes([idx]) for idx in range(256)}

        for new_id in range(256,self.vocab_size) :
            count = self.get_stats(ids)
            if not count :
                self.vocab_len = len(self.vocabulary)
                return
            pair = max(count , key = count.__getitem__)
            ids = self.merge_ids(ids, pair , new_id)
            self.merge[pair] = new_id
            self.vocabulary[new_id] = self.vocabulary[pair[0]] + self.vocabulary[pair[1]]


    def encode(self , s : str) -> list[int]:
        ids = list(map(int, s.encode('UTF-8')))  # convert data to list off ints
        while len(ids) >=2 :
            stats = self.get_stats(ids)
            pair = min(stats , key = lambda p : self.merge.get(p , float('inf')))
            if pair not in self.merge :
                break
            ids = self.merge_ids(ids , pair , self.merge[pair])
        return ids

    def decode(self , ids : list[int]) -> str:

        text = b"".join(self.vocabulary[i] for i in ids)

        text = text.decode("UTF-8" , errors='replace')

        return text

    def to_meta(self) -> dict:
        return {
            'tokenizer' : self.name,
            'vocab_size' : self.vocab_size,
            'merge' : self.merge,
            'vocabulary' : self.vocabulary
        }

    @classmethod
    def from_meta(cls , meta: dict) -> Self:
        if meta.get('tokenizer') != 'bpe' :
            raise ValueError("Invalid tokenizer name.")

        return cls(merge=meta['merge'] ,vocab =  meta['vocabulary'], vocab_len=meta['vocab_size'])


if __name__ == '__main__' :
    tokenizer = BPETokenizer(vocab_len=300)
    st = "Once upon a time, there was a reliable otter named Ollie. He lived in a river with his family. They all loved to play and swim together.One day, Ollie's mom said, Ollie, hurry and get some fish for dinner! Ollie swam fast to catch fish. He saw his friend, the duck. Hi, Ollie! said the duck. Hi, duck! said Ollie. I need to hurry and catch fish for my family.While Ollie was catching fish, he found a big shiny stone. He thought, This is not a fish, but it is so pretty! Ollie took the shiny stone home to show his family. They all looked at the shiny stone and smiled. The shiny stone mad"
    tokenizer.train_tokenizer(st)
    print(st == tokenizer.decode(tokenizer.encode(st)))
    print(tokenizer.merge)
