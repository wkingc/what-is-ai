# Overview

This is the code used to create the presentation at <a href="https://www.kingcopeland.com/what-is-ai/" target="_blank">https://www.kingcopeland.com/what-is-ai/</a>.

The project targets R 4.6.2 and Python 3.15.3. The version files `.R-version` and `.python-version` record these choices for local version managers.

## Render in a dev container

With Docker running, open this folder in VS Code and select **Dev Containers: Reopen in Container**. The first build installs Quarto and TeX Live, then restores the Python and R packages from `requirements.txt` and `renv.lock`. The container keeps its libraries under `/home/ubuntu`, separate from your local environments.

Run `./render.sh` in the container terminal to regenerate the word cloud and `what_is_ai.pdf`. The script renders `what_is_ai.qmd`.

If you already have a container, run **Dev Containers: Rebuild Container** after changing runtime versions or dependencies. The container installs CPU-only PyTorch for the examples and includes the Codex CLI.

## Render locally on macOS

With R 4.6.2, Python 3.15.3, Quarto, TeX Live and the Xcode command line tools installed, run the following from the project root. Use a fresh virtual environment when switching Python versions.

```sh
python3.15 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
Rscript --vanilla -e 'source("renv/activate.R"); renv::restore(prompt = FALSE)'
./render.sh
```
