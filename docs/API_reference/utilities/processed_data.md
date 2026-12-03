<!--
SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
SPDX-FileContributor: Sahil Jhawar

SPDX-License-Identifier: Apache-2.0
-->

Optional information about the processed data product: who made it, under which license it is shared and how to cite it. It is written into every saved file as `processed_data__<key>` (e.g. `processed_data__license`), and shows up as `dataset.metadata.header.processed_data` when the data is loaded with a `DataSet`.

The information is given in a YAML file. All keys are optional, but only the keys listed in `PROCESSED_DATA_KEYS` are allowed. Each key has a type: `author`, `contact`, `institution` and `citation` take a list of strings (a single string counts as a list of one), while `license`, `acknowledgement` and `comment` take a single string. Anything else is rejected.

```yaml
author:
  - Jane Doe
  - John Roe
contact: jane.doe@example.org
institution: Example Institute
license: CC-BY-4.0
citation: Doe et al. (2026), doi:...
```

On the command line, the file is passed with `--author-file`. Without it, `author.yml` or `author.yaml` in the current directory is used, if it exists (having both is an error). Nothing happens if there is no such file. The file is checked first, before anything is downloaded or processed, so a misspelled key stops the run immediately.

```bash
el-paso process rbsp ect-combined 2017-09-08 2017-09-09 --author-file my_info.yaml
```

The default file also works when a recipe or the EL-PASO functions are used from Python, as part of a bigger program. It is looked up once, in the current working directory, by the first of `ep.download`, `ep.extract_variables_from_files` and `ep.save` that runs, and checked right then. In Python, use `ep.load_author_file("my_info.yaml")`, or set the values directly with `ep.set_processed_data(author="Jane Doe", license="CC-BY-4.0")`.

The attributes of the source files are different. They are requested with `GlobalAttributeInfo` and stored as `source_attributes__*`.

::: el_paso.processed_data
