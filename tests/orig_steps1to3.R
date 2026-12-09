################################################################################
### orig_steps1to3.R
### Faithful re-run of ORIGINAL pipeline batch correction (Steps 1-3 only).
### Mirrors Spectre/Code/run.spectre_main.R lines 49-188 with
###   ref.ctrls = NULL (self-alignment, same condition as pyfacs),
###   coFactor  = 7000 (original default), subsample logic unchanged.
### Step 4+ cannot run: run_fastpg_robust/get_gate_threshold are undefined
### in Spectre/Code (verified by grep) — comparison stops at alignment output.
###
### Run from Spectre/ as cwd:
###   Rscript --vanilla ../pyfacs/tests/orig_steps1to3.R
### Optional: set env var ORIG_R_LIBS to prepend an extra library path.
################################################################################

orig_r_libs <- Sys.getenv("ORIG_R_LIBS", unset = "")
if (nzchar(orig_r_libs)) .libPaths(c(orig_r_libs, .libPaths()))
suppressWarnings(RNGkind(kind = "Mersenne-Twister", normal.kind = "Inversion",
                         sample.kind = "Rejection"))

library(Spectre)
library(data.table)
library(dplyr)

source("Code/help_functions.R")  # read.cytofFiles, rename_columns, amshaw, run_with_fallback

metaFile <- "sample.details.csv"
markerFile <- "ORIGINAL MARKERS.csv"
meta_col <- c("Sample", "Group", "Batch", "Donor")
ref.ctrls <- NULL
coFactor <- 7000
output_slug <- "orig_compare"

base_dir <- getwd()
dirs <- list(data = file.path(base_dir, "data"),
             meta = file.path(base_dir, "metadata"),
             out  = file.path(base_dir, paste0("Output_", output_slug)))
out_paths <- list(
  prep    = file.path(dirs$out, "1_Prep"),
  align   = file.path(dirs$out, "2_Alignment"),
  pre_plt = file.path(dirs$out, "2_Alignment", "2.1_Pre_Align_Plots"),
  fine    = file.path(dirs$out, "2_Alignment", "2.2_Fine_Alignment")
)
lapply(out_paths, dir.create, showWarnings = FALSE, recursive = TRUE)

message("\n=== Step 1: Importing and Merging data ===")
data.list <- read.cytofFiles(file.loc = dirs$data, file.type = ".fcs",
                             do.embed.file.names = TRUE)
# NOTE: markers file lives in data/ in this repo (legacy layout)
marker_path <- file.path(dirs$data, markerFile)
if (!file.exists(marker_path)) marker_path <- file.path(dirs$meta, markerFile)
markers <- read.csv(marker_path)
data.list <- lapply(data.list, rename_columns, markers)
cell.dat <- Spectre::do.merge.files(dat = data.list)
meta.dat <- fread(file.path(dirs$meta, metaFile))
cell.dat <- do.add.cols(cell.dat, "FileName", meta.dat, "FileName", rmv.ext = TRUE)

sample_col <- meta_col[1]; group_col <- meta_col[2]
batch_col  <- meta_col[3]; donor_col <- meta_col[4]
marker_names <- markers[[2]]

message("\n=== Step 2: Arcsinh transformation ===")
cell.dat <- do.asinh(cell.dat, use.cols = marker_names, cofactor = coFactor)
transf.cols <- paste0(marker_names, "_asinh")

message("\n=== Step 3: Batch Correction (self-alignment, no refs) ===")
unique_batches <- unique(cell.dat[[batch_col]])
num_batches <- length(unique_batches)
stopifnot(num_batches > 1)

set.seed(42)
if (nrow(cell.dat) > 200000) {
  train_dat <- do.subsample(cell.dat, 200000)
} else {
  train_dat <- cell.dat
}

message("   > Generating Pre-alignment plots...")
set.seed(42)
if (nrow(cell.dat) > 100000) {
  plot_sub <- cell.dat[sample(nrow(cell.dat), 100000), ]
} else {
  plot_sub <- cell.dat
}
plot_sub <- run.umap(plot_sub, use.cols = transf.cols)
cols_keep <- c("FileName", sample_col, group_col, batch_col, "UMAP_X", "UMAP_Y")
fwrite(as.data.frame(plot_sub)[, cols_keep],
       file.path(out_paths$pre_plt, "Pre_coords.csv"))
tryCatch({
  make.colour.plot(plot_sub, "UMAP_X", "UMAP_Y", batch_col, col.type = "factor",
                   filename = file.path(out_paths$pre_plt, "Pre_Batches.png"))
  make.colour.plot(plot_sub, "UMAP_X", "UMAP_Y", group_col, col.type = "factor",
                   filename = file.path(out_paths$pre_plt, "Pre_Groups.png"))
}, error = function(e) message("   ! pre-align plots failed: ", e$message))
rm(plot_sub); gc()

message("   > Training CytoNorm model (self-alignment)...")
cytnrm <- run_with_fallback(
  expr_primary = quote(prep.cytonorm(dat = train_dat,
                                     cellular.cols = transf.cols,
                                     cluster.cols = transf.cols,
                                     batch.col = batch_col,
                                     sample.col = sample_col,
                                     xdim = 10, ydim = 10, meta.k = 5)),
  expr_fallback = quote(amshaw(dat = train_dat,
                               cellular.cols = transf.cols,
                               cluster.cols = transf.cols,
                               batch.col = batch_col,
                               sample.col = sample_col,
                               xdim = 10, ydim = 10, meta.k = 5))
)
cytnrm <- train.cytonorm(model = cytnrm, align.cols = transf.cols)
saveRDS(cytnrm, file.path(out_paths$fine, "CytoNorm_Model.rds"))

message("   > Applying CytoNorm to all data...")
cell.dat <- run.cytonorm(dat = cell.dat, model = cytnrm, batch.col = batch_col)
cluster_cols <- paste0(transf.cols, "_aligned")

message("   > Generating Post-alignment plots...")
if (nrow(cell.dat) > 100000) {
  plot_sub <- cell.dat[sample(nrow(cell.dat), 100000), ]
} else {
  plot_sub <- cell.dat
}
plot_sub <- run.umap(plot_sub, use.cols = cluster_cols)
fwrite(as.data.frame(plot_sub)[, cols_keep],
       file.path(out_paths$fine, "Post_coords.csv"))
tryCatch({
  make.colour.plot(plot_sub, "UMAP_X", "UMAP_Y", batch_col, col.type = "factor",
                   filename = file.path(out_paths$fine, "Post_Batches.png"))
}, error = function(e) message("   ! post-align plots failed: ", e$message))
rm(plot_sub); gc()

# Full aligned matrix for head-to-head metric comparison with pyfacs
fwrite(cell.dat, file.path(out_paths$fine, "Aligned_full.csv"))
message("ORIG_STEPS1TO3_DONE: ", dirs$out)
