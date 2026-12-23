# Rscript real_sets.R OUTDIR (run in an empty directory): package data -> CSV, y first. Rows and columns as published.
out <- commandArgs(TRUE)[1]; w <- function(n, y, X) { X <- as.data.frame(X); stopifnot(length(y) == nrow(X)); write.csv(cbind(y = y, X), file.path(out, paste0("R_", n, ".csv")), row.names = FALSE) }
g <- function(n, p, o = n) { e <- new.env(); data(list = n, package = p, envir = e); get(o, e) }
v <- g("NIR", "chemometrics"); w("NIR", v$yGlcEtOH$Glucose, v$xNIR); v <- g("PAC", "chemometrics"); w("PAC", v$y, v$X)
v <- g("gasoline", "pls"); w("gasoline", v$octane, unclass(v$NIR)); v <- g("cellulose", "ropls"); w("cellulose", v$viscoVn, v$nirMN); v <- g("sacurine", "ropls"); w("sacurine", v$sampleMetadata$age, v$dataMatrix)
v <- g("nir", "kohonen"); w("nir", v$composition[, 1], v$spectra); v <- g("degelder", "kohonen"); w("degelder", v$properties[, "cell.vol"], v$patterns)
v <- g("liver.toxicity", "mixOmics"); w("liver.toxicity", v$clinic[, 1], v$gene); v <- g("nutrimouse", "mixOmics"); w("nutrimouse", v$lipid[, 1], v$gene)
v <- g("multidrug", "mixOmics"); k <- which(colSums(is.na(v$compound)) == 0)[1]; w("multidrug", v$compound[, k], v$ABC.trans); v <- g("mice", "spls"); w("mice", v$y[, 1], v$x); v <- g("yeast", "spls"); w("yeast", v$y[, 1], v$x)
e <- new.env(); data("eyedata", package = "flare", envir = e); w("eyedata", e$y, e$x); e <- new.env(); data("wheat", package = "BGLR", envir = e); w("wheat", e$wheat.Y[, 1], e$wheat.X); e <- new.env(); data("mice", package = "BGLR", envir = e); w("mice_bmi", e$mice.pheno$Obesity.BMI, e$mice.X)
v <- g("datafls", "BMS"); w("datafls", v$y, v[names(v) != "y"]); library(qtl); for (n in c("multitrait", "listeria", "hyper")) { v <- g(n, "qtl"); w(n, v$pheno[, 1], pull.geno(v)) }
e <- new.env(); data("BloodBrain", package = "caret", envir = e); w("BloodBrain", e$logBBB, e$bbbDescr); e <- new.env(); data("cox2", package = "caret", envir = e); w("cox2", log10(e$cox2IC50), e$cox2Descr)
f <- function(n, p, y, drop = NULL, csv = n) { v <- g(n, p); v[] <- lapply(v, function(q) if (inherits(q, "labelled")) as.numeric(q) else q); w(csv, v[[y]], v[setdiff(names(v), c(y, drop))]) }
f("ash", "chemometrics", "SOT", grep("^log", names(g("ash", "chemometrics")), value = TRUE)); f("College", "ISLR", "Grad.Rate"); f("CASchools", "AER", "read", c("district", "school", "math")); f("HousePrices", "AER", "price"); f("diabetes", "faraway", "glyhb", c("id", "location"), "glyhb"); f("kanga", "faraway", "basilar.length")
f("Salaries", "carData", "salary"); f("SLID", "carData", "wages"); f("Leinhardt", "carData", "infant"); f("Ornstein", "carData", "interlocks"); f("ozone", "faraway", "O3"); f("gala", "faraway", "Species", "Endemics")
