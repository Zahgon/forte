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
import logging
from typing import Dict, Any

from forte.data.data_pack import DataPack
from forte.processors.base import PackProcessor

__all__ = [
    "LowerCaserProcessor",
]


class LowerCaserProcessor(PackProcessor):
    def _process(self, input_pack: DataPack):
        pass

    @classmethod
    def default_configs(cls) -> Dict[str, Any]:
        """
        Default configurations for this processor, it contains the following
        configuration values:

        - "custom_substitutions": a dictionary contains the mapping
            used to conduct lower case, {"İ": "i"}. The length (`len`) of the
            two string must be the same.

        Returns:

        """
        return {
            "custom_substitutions": {},
            "@no_typecheck": ["custom_substitutions"],
        }
