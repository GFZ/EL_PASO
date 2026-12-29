#!/bin/bash

# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

# Job script for both Slurm (sbatch) and PBS (qsub). Each scheduler reads its own
# directives and treats the other's as comments, so keep both blocks in sync.
# They must stay above the first command.

#SBATCH --job-name=data_processing
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=4G
#SBATCH --output=output_%j.log
#SBATCH --reservation=download

# PBS Professional / OpenPBS syntax. On Torque, use "-l nodes=1:ppn=16,mem=4gb" instead.
#PBS -N data_processing
#PBS -l select=1:ncpus=16:mem=4gb
#PBS -j oe

set -euo pipefail

# Slurm passes the time range as arguments, PBS as environment variables (qsub -v)
START_TIME=${1:-${START_TIME:?no start time given}}
END_TIME=${2:-${END_TIME:?no end time given}}

# PBS starts jobs in the home directory, Slurm in the directory of submission
cd "${PBS_O_WORKDIR:-$PWD}"

# Adapt everything below: the paths, and the mission, recipe and options to process.
# See `el-paso list-recipes` and `el-paso process MISSION RECIPE --help`.
EL_PASO=/path/to/EL_PASO/.venv/bin/el-paso
RAW_DATA_PATH=/path/to/raw_data
PROCESSED_DATA_PATH=/path/to/processed_data

echo "Processing data from $START_TIME to $END_TIME"

# Keep --num-cores equal to the number of cores requested above
"$EL_PASO" process poes meped "$START_TIME" "$END_TIME" \
    --num-cores 16 \
    --raw-data-path "$RAW_DATA_PATH" \
    --processed-data-path "$PROCESSED_DATA_PATH"
