#!/usr/bin/env bash
# Kept for copies of the Colab notebook saved before start_kaggle.sh was renamed to start_colab.sh.
# exec replaces this process, so arguments, environment, output, signals and the exit code pass through.
exec bash "$(dirname "${BASH_SOURCE[0]}")/start_colab.sh" "$@"
