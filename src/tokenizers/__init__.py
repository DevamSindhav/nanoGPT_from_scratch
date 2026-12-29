from .basetokenizer import BaseTokenizer
from .bytetokenizer import ByteTokenizer
from .chartokenizer import CharTokenizer

def load_tokenizer(meta : dict ) -> BaseTokenizer:
    name = meta.get('tokenizer')
    if  name not in ('byte' , 'char') :
        raise ValueError("Invalid Tokenizer")

    if name == 'byte' :
        return ByteTokenizer.from_meta(meta)

    return CharTokenizer.from_meta(meta)
