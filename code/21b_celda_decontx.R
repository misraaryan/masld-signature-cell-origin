suppressMessages({library(celda); library(Matrix)})
cat("celda", as.character(packageVersion("celda")), "\n")
for (f in list.files("celda_check", pattern="\\.mtx$")) {
  s <- sub("\\.mtx$", "", f)
  x <- as(readMM(file.path("celda_check", f)), "CsparseMatrix")
  z <- read.csv(file.path("celda_check", paste0(s, "_z.csv")), header=FALSE)[[1]]
  set.seed(12345)
  r <- decontX(x, z=z, delta=c(10,10), estimateDelta=FALSE, verbose=FALSE)
  write.csv(data.frame(theta=r$contamination), file.path("celda_check", paste0(s, "_celda_theta.csv")), row.names=FALSE)
  cat(s, ncol(x), "median", median(r$contamination), "\n")
}
