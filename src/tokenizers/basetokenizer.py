from abc import ABC, abstractmethod
from typing import Self


class BaseTokenizer(ABC) :

    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        pass

    @abstractmethod
    def encode(self , s : str) -> list[int]:
        pass

    @abstractmethod
    def decode(self , ids : list[int]) -> str:
        pass

    @abstractmethod
    def to_meta(self) -> dict:
        pass

    @classmethod
    @abstractmethod
    def from_meta(cls , meta: dict) -> Self:
        pass