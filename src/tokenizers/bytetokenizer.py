from typing import Self

from .basetokenizer import BaseTokenizer

#a byte level tokenizer.

class ByteTokenizer(BaseTokenizer) :

    @property
    def name(self) -> str:
        return 'byte'

    @property
    def vocab_size(self) -> int:
        return 256 # a byte can have total 256 different values (0...255)

    def encode(self , s : str) -> list[int]:
        return list(s.encode('utf-8'))


    def decode(self , ids : list[int]) -> str:
        # errors = replace // replaces any unknown byte patterns decoder may encounter.
        return bytes(ids).decode(encoding='utf-8' , errors='replace')


    def to_meta(self) -> dict:
        return {
            'tokenizer' : self.name,
            'vocab_size' : self.vocab_size,
        }
    @classmethod
    def from_meta(cls , meta: dict) -> Self:
        if not meta.get('tokenizer') == 'byte' :
            raise ValueError("Not a byte tokenizer")
        return cls()