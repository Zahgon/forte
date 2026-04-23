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
from typing import Optional

from forte.common.exception import ProcessExecutionException
from forte.data.data_pack import DataPack
from forte.data.multi_pack import MultiPack
from forte.processors.base.writers import PackWriter, MultiPackWriter


class PackIdJsonPackWriter(PackWriter):
    """
    A writer implementation that writes data pack to disk. The default
    serialization uses json. The file name of each data pack
    is the auto generated pack id of each pack.
    """

    def sub_output_path(self, pack: DataPack) -> Optional[str]:
        pass


class PackIdPicklePackWriter(PackIdJsonPackWriter):
    """
    A writer implementation that writes data pack to disk. The default
    serialization uses Python's default pickle (in binary). The file name of
    each data pack is the auto generated pack id of each pack.
    """

    @classmethod
    def default_configs(cls):
        """
        Update the default config and set the default `serialize_method` value
        to `pickle`.

        Returns: The default configuration of this writer.
        """
        return {"serialize_method": "pickle"}


class PackNameJsonPackWriter(PackWriter):
    """
    A writer implementation that writes data pack to disk. The default
    serialization uses json. The file name of
    each data pack is the assigned name of each pack.
    """

    def sub_output_path(self, pack: DataPack) -> Optional[str]:
        pass


class PackNamePicklePackWriter(PackNameJsonPackWriter):
    """
    A writer implementation that writes data pack to disk. The default
    serialization uses Python's default pickle (in binary). The file name of
    each data pack is the assigned name of each pack.
    """

    @classmethod
    def default_configs(cls):
        """
        Update the default config and set the default `serialize_method` value
        to `pickle`.

        Returns: The default configuration of this writer.
        """
        return {"serialize_method": "pickle"}


class AutoNamePackWriter(PackWriter):
    """
    A writer implementation that writes data pack to disk. The file name of
    each data pack will be the assigned `pack_name` if provided, or the auto
    generated `pack_id`.
    """

    def sub_output_path(self, pack: DataPack) -> Optional[str]:
        pass


class PackNameMultiPackWriter(MultiPackWriter):
    def pack_name(self, pack: DataPack) -> str:
        pass

    def multipack_name(self, pack: MultiPack) -> str:
        pass


class PackIdMultiPackWriter(MultiPackWriter):
    def pack_name(self, pack: DataPack) -> str:
        pass

    def multipack_name(self, pack: MultiPack) -> str:
        pass
