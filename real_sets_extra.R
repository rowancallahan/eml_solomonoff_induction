# Rscript real_sets_extra.R OUTDIR IRON.zip TPOD.RData (run in an empty directory): the three added sets -> CSV, y first; genotypes only, as numbers 1, 2, 3 (iron: SS, SB, BB) or as published
a <- commandArgs(TRUE); w <- function(n, y, X) { stopifnot(length(y) == nrow(X)); write.csv(cbind(y = y, as.data.frame(X)), file.path(a[1], paste0("R_", n, ".csv")), row.names = FALSE) }
library(qtl); data(bristle3); w("bristle3", bristle3$pheno$SBmale, pull.geno(bristle3))
r <- function(f) read.csv(unz(a[2], f), comment.char = "#", na.strings = c("-", "NA"), stringsAsFactors = FALSE)
g <- r("iron_geno.csv"); p <- r("iron_pheno.csv"); stopifnot(identical(g$id, p$id), unlist(g[-1]) %in% c("SS", "SB", "BB", NA)); w("iron", p$liver, sapply(g[-1], match, c("SS", "SB", "BB")))
e <- new.env(); load(a[3], envir = e); w("tpod", e$y, e$gen)
