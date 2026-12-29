from typing import Self

from .basetokenizer import BaseTokenizer

#a character level tokenizer.

class CharTokenizer(BaseTokenizer) :

    def __init__(self , vocab :list[str] | None = None):
        #check if all chars can b represented in uint16.
        if vocab is not None and len(vocab) > 65535 :
            raise ValueError("Vocabulary is too large")

        self.vocabulary : list[str] = []

        self.stoi : dict = {}
        self.itos : dict = {}

        if vocab is not None:
            self.vocabulary = vocab
            self.stoi = {ch: i for i, ch in enumerate(self.vocabulary)}
            self.itos = {i: ch for i, ch in enumerate(self.vocabulary)}

    @property
    def name(self) -> str:
        return 'char'

    @property
    def vocab_size(self) -> int:
        return len(self.vocabulary)

    def set_vocabulary(self, data : str) -> None:
        self.vocabulary = list(sorted(set(data)))
        # check if all chars can b represented in uint16.
        if len(self.vocabulary) > 65535:
            raise ValueError("Vocabulary is too large")

        self.stoi = {ch:i for i,ch in enumerate(self.vocabulary)}
        self.itos = {i:ch for i,ch in enumerate(self.vocabulary)}



    def encode(self , s : str) -> list[int]:
        return [self.stoi[ch] for ch in s]


    def decode(self , ids : list[int]) -> str:
        return ''.join([self.itos[i] for i in ids])


    def to_meta(self) -> dict:
        return {
            'tokenizer' : self.name,
            'vocab_size' : self.vocab_size,
            'vocabulary' : self.vocabulary,
            'stoi' : self.stoi,
            'itos' : self.itos
        }
    @classmethod
    def from_meta(cls , meta: dict) -> Self:
        if not meta.get('tokenizer') == 'char' :
            raise ValueError("Not a char tokenizer")
        return cls(meta['vocabulary'])