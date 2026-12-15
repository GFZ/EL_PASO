# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for the system tests.

Import them as ``from tests.system.helpers import ...`` (``pytest.ini`` puts the repository root on the path).
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from datetime import datetime

    from el_paso.dataset import DataSet
    from el_paso.saving_strategy import SavingStrategy

DATA_PATH = Path(__file__).parent / "data"
"""Test data downloaded from Hugging Face by ``download_data_for_tests.sh``."""

RAW_DATA = DATA_PATH / "raw"
"""Raw input files of the recipes."""

REFERENCE_DATA = DATA_PATH / "processed"
"""Reference outputs the processed data is compared against."""

SYNTHETIC_REFERENCE_DATA = DATA_PATH / "synthetic"
"""Reference outputs of the tests that run recipes on synthetic input files (see `tests.system.synthetic`)."""


def assert_matches_reference(
    dataset_class: type[DataSet],
    make_strategy: Callable[[Path], SavingStrategy],
    processed_data_path: str | Path,
    start_time: datetime,
    end_time: datetime,
    *,
    renew_solution: bool,
    reference_path: Path = REFERENCE_DATA,
    rtol: float = 1e-5,
) -> None:
    """Compare the output a recipe wrote to ``processed_data_path`` with the stored reference output.

    With ``renew_solution`` (``--renew_solution=true``), every output file of the strategy is first copied
    over the reference, so a strategy that later gains more output files stays covered.

    Args:
        dataset_class (type[DataSet]): The DataSet class used to load both outputs, e.g. ``GFZDataSet``.
        make_strategy (Callable[[Path], SavingStrategy]): Builds the saving strategy the recipe used, for a
            given base directory. It is called once for ``processed_data_path`` and once for ``reference_path``.
        processed_data_path (str | Path): Where the recipe wrote its output.
        start_time (datetime): Start of the compared interval.
        end_time (datetime): End of the compared interval.
        renew_solution (bool): Overwrite the reference with the new output before comparing.
        reference_path (Path): Base directory of the reference output. Defaults to `REFERENCE_DATA`.
        rtol (float): Relative tolerance for numeric values. Defaults to 1e-5.

    Raises:
        AssertionError: If the processed output differs from the reference.
    """
    processed_strategy = make_strategy(Path(processed_data_path))
    reference_strategy = make_strategy(reference_path)

    if renew_solution:
        _copy_outputs(processed_strategy, reference_strategy, start_time, end_time)

    processed = dataset_class(saving_strategy=processed_strategy, start_time=start_time, end_time=end_time)
    reference = dataset_class(saving_strategy=reference_strategy, start_time=start_time, end_time=end_time)

    reference.assert_equal(processed, rtol=rtol)


def _copy_outputs(source: SavingStrategy, target: SavingStrategy, start_time: datetime, end_time: datetime) -> None:
    """Copy every existing output file of ``source`` to the matching file path of ``target``.

    `get_file_path` needs the strategy's own rounded intervals (e.g. full months for `MonthlyRBStrategy`),
    not the raw start and end time, to compute the file names.
    """
    for interval_start, interval_end in source.get_time_intervals_to_save(start_time, end_time):
        for output_file in source.output_files:
            source_path = source.get_file_path(interval_start, interval_end, output_file)
            if not source_path.exists():
                continue
            target_path = target.get_file_path(interval_start, interval_end, output_file)
            target_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(source_path, target_path)


def assert_outputs_written(strategy: SavingStrategy, start_time: datetime, end_time: datetime) -> None:
    """Assert that a recipe wrote at least one output file of ``strategy`` between ``start_time`` and ``end_time``.

    `assert_matches_reference` alone would pass when neither the processed nor the reference output exists.
    """
    expected = [
        strategy.get_file_path(interval_start, interval_end, output_file)
        for interval_start, interval_end in strategy.get_time_intervals_to_save(start_time, end_time)
        for output_file in strategy.output_files
    ]
    assert any(path.exists() for path in expected), f"no output file was written, expected one of {expected}"
