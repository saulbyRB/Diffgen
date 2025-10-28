# diffgen/imputation/base/base.py

from abc import ABC, abstractmethod

class BaseImputer(ABC):
    @abstractmethod
    def impute(self, observed_images, masks, **kwargs):
        pass