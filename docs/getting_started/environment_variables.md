<!--
SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
SPDX-FileContributor: Sahil Jhawar

SPDX-License-Identifier: Apache-2.0
-->

# Environment variables

All of these variables are optional, except for the credentials of the data sources you use.
Set them in your shell before starting Python or `el-paso`:

```bash
export EL_PASO_RAW_DATA_PATH=/data/raw
```

## Downloads

| Variable | Default | Effect |
|---|---|---|
| `EL_PASO_SKIP_DOWNLOAD` | off | Skip every download made with `ep.download` and use the files already on disk. Recipes that load data through pyspedas use its local files only. Same as `ep.skip_download = True`. |
| `EL_PASO_EXIT_AFTER_DOWNLOAD` | off | Stop a recipe with exit code 0 once its downloads are done, without processing. Same as `ep.exit_after_download = True`. Has no effect if downloads are skipped. |
| `EL_PASO_FTPS_HOSTS` | empty | Comma-separated host names whose `https://` URLs `ep.download` fetches over FTPS instead, one file at a time. Adds to `ep.ftps_hosts`. See [If a server drops HTTPS connections](command_line.md#if-a-server-drops-https-connections). |

`EL_PASO_SKIP_DOWNLOAD` and `EL_PASO_EXIT_AFTER_DOWNLOAD` are off if unset, empty, or set to `0`, `false`, `no` or
`off` (in any case). Any other value switches them on.

## Data directories

| Variable | Default | Effect |
|---|---|---|
| `EL_PASO_RAW_DATA_PATH` | `.` | Default of the `--raw-data-path` option of the recipe commands. |
| `EL_PASO_PROCESSED_DATA_PATH` | `.` | Default of the `--processed-data-path` option of the recipe commands. |
| `EL_PASO_MODEL_DATA_PATH` | `~/.elpaso` | Where the coefficients of the pitch-angle distribution model (Smirnov et al., 2022) are stored. |
| `EL_PASO_INDICES_SW_PARAM_DATA_PATH` | `~/.elpaso` | Where geomagnetic indices and solar wind parameters are stored. |

The raw and processed data paths only apply to the command line. An option given on the command line takes precedence,
and recipes called from Python use their `raw_data_path` and `processed_data_path` arguments.

## Processing

| Variable | Default | Effect |
|---|---|---|
| `EL_PASO_USE_MAG_FIELD_CACHE` | on | Set to `0`, `false`, `no`, `off` or an empty value to disable the cache of magnetic field results. |
| `HOME` | set by the system | The magnetic field cache is stored in `$HOME/.elpaso/joblib_cache`. |

## Credentials

Each of these is only needed for the listed data source, and only if the credentials are not passed as arguments.

| Variables | Used for |
|---|---|
| `CLIENT_ID`, `CLIENT_SECRET` | ESA Space Weather Service: the NGRM and PROBA-V EPT recipes |
| `ERG_USER`, `ERG_PASSWORD` | ERG Science Center: the Arase XEP real-time recipe |
| `GSSC_USER`, `GSSC_PASS` | ESA GSSC FTP server: the GSSC EMU recipes |
| `SPACETRACK_USER`, `SPACETRACK_PASS` | Space-Track: `ep.download_omm`, which the GSSC EMU recipes also use |

!!! warning
    Never commit credentials or put them into scripts that you share.

`el-paso inspect --auth-env USER_VARIABLE:PASSWORD_VARIABLE` reads the login for a remote file from any two variables
you name, see [Inspecting a remote file](command_line.md#inspecting-a-remote-file).

## Installation

The `irbem-elpaso` dependency reads these while it compiles the IRBEM library. They have no effect afterwards.

| Variable | Default | Effect |
|---|---|---|
| `IRBEM_MARCH_NATIVE` | on | Optimize for the CPU of the current machine. Set to `0` if the installation will be used on other machines, for example in a container. |
| `IRBEM_REBUILD` | off | Set to `1` to compile the library even if a working one already exists. |

## Dependencies

| Variable | Default | Effect |
|---|---|---|
| `THM_REMOTE_DATA_DIR` | Berkeley server | Read by pyspedas: the server for THEMIS data. The THEMIS recipes that switch to SPDF keep a server set here, unless it is the Berkeley one. |

## Development

| Variable | Effect |
|---|---|
| `ESA_CLIENT_ID`, `ESA_CLIENT_SECRET` | The ESA credentials for the tests, which are skipped without them. The recipes read `CLIENT_ID` and `CLIENT_SECRET` instead. |
