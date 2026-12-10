# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Sahil Jhawar
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

import el_paso as ep
import pytest
from el_paso.recipes import _global_attributes

_RECIPES_DIR = Path(_global_attributes.__file__).parent
_MISSION_LISTS = {
    "arase": _global_attributes.ERG_SWX_XEP_TEXT,
    "gps": _global_attributes.LANL_GPS_ASCII,
    "lanl_geogrid": _global_attributes.LANL_GEOGRID_ASCII,
    "esa": _global_attributes.ESA_NGRM_CSV,
    "probav": _global_attributes.PROBAV_EPT_ASCII,
}


@pytest.mark.minimal
@pytest.mark.standard
def test_every_terms_folder_is_loaded() -> None:
    assert {folder.parent.name for folder in _RECIPES_DIR.glob("*/terms")} == set(_MISSION_LISTS)


@pytest.mark.minimal
@pytest.mark.standard
@pytest.mark.parametrize("mission", sorted(_MISSION_LISTS))
def test_terms_are_loaded_verbatim_from_their_files(mission: str) -> None:
    infos = _MISSION_LISTS[mission]
    files = sorted((_RECIPES_DIR / mission / "terms").glob("*.txt"))

    assert [info.name for info in infos] == [file.stem for file in files]
    for info, file in zip(infos, files, strict=True):
        assert info.value == file.read_text().strip()
        assert info.value
        assert (file.parent / f"{file.name}.license").exists()


@pytest.mark.minimal
@pytest.mark.standard
def test_attribute_lists_have_unique_keys() -> None:
    lists = {
        name: value
        for name, value in vars(_global_attributes).items()
        if isinstance(value, list) and value and all(isinstance(item, ep.GlobalAttributeInfo) for item in value)
    }
    assert len(lists) >= 10

    for name, infos in lists.items():
        keys = [info.key for info in infos]
        assert len(keys) == len(set(keys)), name
