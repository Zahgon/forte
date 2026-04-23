# Copyright 2020 The Forte Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Data augmentation operation for the Random Word Splitting operation.
Randomly choose n words (With length greater than 1) and split it at a random
position. Do this n times, where n = alpha * input length.
Example: Original Text -> "I will be there soon." ,
Augmented Text -> "I w ill be there so on."
"""

from math import ceil
import random
from typing import List, Iterable

from forte.data.data_pack import DataPack
from forte.data.ontology import Annotation
from forte.processors.data_augment.algorithms.base_data_augmentation_op import (
    BaseDataAugmentationOp,
)
from forte.utils.utils import get_class

__all__ = ["RandomWordSplitDataAugmentOp"]


class RandomWordSplitDataAugmentOp(BaseDataAugmentationOp):
    r"""
    This class creates an operation to perform Random Word Splitting.
    It randomly chooses n words in a sentence and splits each word at
    a random position where n = alpha * input length.
    alpha indicates the percent of the words in a sentence that are changed.
    """

    def augment(self, data_pack: DataPack) -> bool:
        r"""
        This function splits a given word at a random position and replaces
        the original word with 2 split parts of it.
        """
        pass

    @classmethod
    def default_configs(cls):
        """
        Returns:
            A dictionary with the default config for this processor.

        Additional keys for determining how many words will be split:
            - alpha (float):
                0 <= alpha <= 1. indicates the percent of the words
                in a sentence that are changed.
            - augment_entry (str):
                Defines the entry the processor will augment.
                It should be a full qualified name of the entry class.
                For example, "ft.onto.base_ontology.Sentence".
        """
        return {
            "augment_entry": "ft.onto.base_ontology.Token",
            "alpha": 0.1,
        }
