source("renv/activate.R")
renv::restore(prompt = FALSE)
if (!requireNamespace("languageserver", quietly = TRUE)) {
    renv::install("languageserver")
}

# VS Code can launch R with --no-init-file, bypassing renv activation.
editor_library <- "/home/ubuntu/vscode-r-library"
if (!dir.exists(editor_library)) {
    stopifnot(file.symlink(.libPaths()[1], editor_library))
}
