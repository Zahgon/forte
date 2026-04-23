# Copyright 2019 The Forte Authors. All Rights Reserved.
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
BERT encoder and BERT classifier. BERT classifier takes in fine-tuned BERT
encoder.
"""
import os
from typing import Optional, cast
from forte.utils import create_import_error_msg
from forte.common.configuration import Config

try:
    import torch
    from torch.nn import Parameter
except ImportError as e1:
    raise ImportError(
        create_import_error_msg("torch", "ir", "Information Retrieval supports")
    ) from e1

try:
    from texar.torch.modules.pretrained import PretrainedBERTMixin
    from texar.torch.modules.encoders import BERTEncoder as TxBERTEncoder
    from texar.torch.modules.classifiers import (
        BERTClassifier as TxBERTClassifier,
    )
except ImportError as e1:
    raise ImportError(
        create_import_error_msg("texar-pytorch", "ir", "IR support")
    ) from e1


__all__ = ["BERTEncoder", "BERTClassifier"]


class BERTClassifier(TxBERTClassifier, PretrainedBERTMixin):
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        hparams = self.default_hparams()
        hparams.update(kwargs)

        self.load_pretrained_config(hparams=hparams)

        super().__init__(
            pretrained_model_name=self.pretrained_model_name,
            cache_dir=self.cache_dir,
        )

        self.init_pretrained_weights(prefix=self._hparams.prefix)

    def default_hparams(self):
        params = super().default_hparams()
        params.update(self.kwargs)
        return params

    def load_pretrained_config(
        self,
        pretrained_model_name: Optional[str] = None,
        cache_dir: Optional[str] = None,
        hparams=None,
    ):
        r"""Load paths and configurations of the pre-trained model.

        Args:
            pretrained_model_name (optional): A str with the name
                of a pre-trained model to load. If `None`, will use the model
                name in :attr:`hparams`.
            cache_dir (optional): The path to a folder in which the
                fine-tuned model is present.
            hparams (dict or HParams, optional): Hyperparameters. Missing
                hyperparameter will be set to default values. See
                :meth:`default_hparams` for the hyperparameter structure
                and default values.
        """
        pass

    def _init_from_checkpoint(
        self, pretrained_model_name: str, cache_dir: str, **kwargs
    ):
        # pylint: disable=import-outside-toplevel
        pass

    def _name_to_variable(self, name: str) -> Parameter:
        """
        Cast return value of method of the super class
        `texar.torch.module.PretrainedBertMixin._name_to_variable` to avoid
        type errors
        """
        pass


class BERTEncoder(TxBERTEncoder):
    # pylint: disable=unused-argument
    def load_pretrained_config(
        self,
        pretrained_model_name: Optional[str] = None,
        cache_dir: Optional[str] = None,
        hparams=None,
    ):
        # pylint: disable=attribute-defined-outside-init
        pass

    def init_pretrained_weights(self):
        pass

    @staticmethod
    def default_hparams():
        params = BERTEncoder.default_hparams()
        params["model_dir"] = None
        return params
