
from abc import ABC, abstractmethod
#using and abstract base class, so every baseLLM will have to use this method. 

class BaseLLM(ABC):

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        json_mode: bool = False
    ) -> str:
        pass
