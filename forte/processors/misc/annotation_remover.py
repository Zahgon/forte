from typing import Any, Dict

from forte.data.data_pack import DataPack
from forte.data.ontology.core import Entry
from forte.processors.base import PackProcessor
from forte.utils import get_class

__all__ = ["AnnotationRemover"]


class AnnotationRemover(PackProcessor):
    def _process(self, input_pack: DataPack):
        pass

    @classmethod
    def default_configs(cls) -> Dict[str, Any]:
        return {"removal_types": []}
