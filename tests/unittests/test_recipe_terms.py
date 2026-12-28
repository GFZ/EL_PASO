# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Sahil Jhawar
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

import el_paso as ep
import pytest
from el_paso import recipes

_RECIPES_DIR = Path(recipes.__file__).parent


@pytest.mark.minimal
@pytest.mark.standard
def test_from_text_files_reads_stripped_text(tmp_path: Path) -> None:
    (tmp_path / "Rules_of_use.txt").write_text("Open data.\n")
    (tmp_path / "Acknowledgement.txt").write_text("Thank you.")
    (tmp_path / "notes.md").write_text("ignored")

    assert ep.GlobalAttributeInfo.from_text_files(tmp_path) == [
        ep.GlobalAttributeInfo("Acknowledgement", value="Thank you."),
        ep.GlobalAttributeInfo("Rules_of_use", value="Open data."),
    ]


@pytest.mark.minimal
@pytest.mark.standard
@pytest.mark.parametrize("folder", sorted(_RECIPES_DIR.glob("*/terms")), ids=lambda folder: folder.parent.name)
def test_every_terms_file_has_text_and_a_license(folder: Path) -> None:
    infos = ep.GlobalAttributeInfo.from_text_files(folder)

    assert infos
    assert all(info.value for info in infos)
    for file in folder.glob("*.txt"):
        assert (folder / f"{file.name}.license").exists()
