#!/bin/sh

set -e

for config in config/train_wikitext.py config/train_wikitext_mqa.py config/train_bookcorpus.py config/train_bookcorpus_mqa.py
do
    printf "\n\033[36m====================================\033[0m\n"
    printf "\033[36mStarting training: %s\033[0m\n" "$config"
    printf "\033[36m====================================\033[0m\n"

    python -u train.py "$config" || {
        exit_code=$?
        printf "\033[31mTraining failed: %s\033[0m\n" "$config"
        exit "$exit_code"
    }
done

printf "\n\033[32mAll four training runs completed!\033[0m\n"