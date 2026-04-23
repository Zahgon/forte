# Copyright 2022 The Forte Authors. All Rights Reserved.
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
from typing import Any, Dict, Optional, cast

from forte.common import constants
from forte.data.base_pack import PackType
from forte.data.ontology.core import Entry, FList, FDict
from forte.data.ontology.top import (
    Annotation,
    Link,
    Group,
    Generics,
    AudioAnnotation,
    ImageAnnotation,
    MultiPackGeneric,
    MultiPackGroup,
    MultiPackLink,
    Payload,
    SinglePackEntries,
    MultiPackEntries,
)
from forte.utils import get_class, get_full_module_name

logger = logging.getLogger(__name__)

__all__ = ["EntryConverter"]


class EntryConverter:
    r"""
    Facilitate the conversion between entry data in list format from
    ``DataStore`` and entry class object.
    """

    def __init__(self) -> None:
        # Mapping from entry's tid to the entry objects for caching
        self._entry_dict: Dict[int, Entry] = {}

    def save_entry_object(
        self,
        entry: Any,
        pack: PackType,
        allow_duplicate: bool = True,
    ):
        # pylint: disable=protected-access
        """
        Save an existing entry object into DataStore.
        """
        pass

    def get_entry_object(
        self, tid: int, pack: PackType, type_name: Optional[str] = None
    ) -> Entry[Any]:
        """
        Convert a tid to its corresponding entry object.
        """

        # Check if the tid is cached
        if tid in self._entry_dict:
            return self._entry_dict[tid]

        data_store_ref = pack._data_store  # pylint: disable=protected-access
        if type_name is None:
            _, type_name = data_store_ref.get_entry(tid=tid)
        entry_class = get_class(type_name)
        entry: Entry
        # pylint: disable=protected-access
        # Here the entry arguments are optional (begin, end, parent, ...) and
        # the value can be arbitrary since they will all be routed to DataStore.
        if data_store_ref._is_annotation(type_name):
            entry = entry_class(pack=pack, begin=0, end=0)
        elif any(
            data_store_ref._is_subclass(type_name, type_class)
            for type_class in SinglePackEntries + MultiPackEntries
        ):
            entry = entry_class(pack=pack)
        else:
            valid_entries: str = ", ".join(
                map(get_full_module_name, SinglePackEntries + MultiPackEntries)
            )
            raise ValueError(
                f"Invalid entry type {type_name}. A valid entry should be an"
                f" instance of {valid_entries}."
            )

        # Remove the new tid and direct the entry object to the correct tid.
        if entry.tid in self._entry_dict:
            self._entry_dict.pop(entry.tid)
        if entry.tid in pack._pending_entries:
            pack._pending_entries.pop(entry.tid)
        data_store_ref.delete_entry(tid=entry.tid)
        entry._tid = tid

        self._entry_dict[tid] = entry
        return entry
