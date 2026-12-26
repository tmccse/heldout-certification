# Usage: Rscript run_OVESEG.R <folder> <permutations> <cores>        (or: Rscript run_OVESEG.R check)
# OVESEG-test (Chen et al. 2021) with the functions of the Bioconductor package. OVESEGtest() itself lists every combination of M classes
# (over one billion for M = 16 of 33) and cannot run here. A gene only needs the combination of its own M highest classes, so only those are
# passed on, in small blocks. Second, with thousands of samples every F-test p-value can be 0; fdrtool then calls all genes null instead of none.
# If every gene rejects "its M highest classes are equal" after Bonferroni correction, that null hypothesis gets weight 0. Seeds, statistics,
# permutations and p-values are otherwise the package's own; "check" compares both on small data.
suppressPackageStartupMessages({library(OVESEG); library(parallel)}); P <- asNamespace("OVESEG"); t0 <- Sys.time()
weights_null <- function(y, group) {          # postProbNull() of the package, with the one rule above
  st <- P$OVESEGtstat(y, group, order.return = TRUE, lmfit.return = TRUE); K <- nlevels(group); mu <- st$fit$coefficients; n <- as.numeric(table(group)); G <- nrow(y); o <- st$groupOrder
  mo <- matrix(mu[cbind(rep(seq_len(G), K), c(o))], G); no <- matrix(n[o], G); cn <- t(apply(no, 1, cumsum)); c1 <- t(apply(no * mo, 1, cumsum)); c2 <- t(apply(no * mo^2, 1, cumsum))
  W <- matrix(0, G, K - 1); S <- matrix(0, G, K); skipped <- 0
  for (M in K:2) {
    p <- pf(pmax(0, c2[, M] - c1[, M]^2 / cn[, M]) / (M - 1) / st$fit$s2.post, M - 1, st$fit$df.total, lower.tail = FALSE); left <- S[, M] < 1; l <- numeric(G)
    if (any(left) && max(p) * G <= 0.05) skipped <- skipped + 1
    else if (any(left)) { i <- rep(seq_len(G), ceiling(1000 * pmax(0, 1 - S[, M]))); l[left] <- fdrtool::fdrtool(p[i], statistic = "pvalue", plot = FALSE, verbose = FALSE)$lfdr[!duplicated(i)]
      if (any(is.na(l))) { ok <- left & !is.na(l); l[is.na(l)] <- approx(p[ok], l[ok], p[is.na(l)], rule = 2, ties = mean)$y } }          # fdrtool can leave a gene undefined: value between its neighbours
    W[, M - 1] <- pmax(0, 1 - S[, M]) * l; S[, M - 1] <- W[, M - 1] + S[, M]
  }
  message("null hypotheses rejected for every gene (weight 0): ", skipped, " of ", K - 1); list(W = W, groupOrder = o)
}
test <- function(y, group, NumPerm, cores, seed = 111, block = 40) {
  group <- factor(as.character(group)); K <- nlevels(group); gid <- as.integer(group)
  pp <- suppressWarnings(weights_null(y, group)); st <- P$OVESEGtstat(y, group)
  message("weights finished: ", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), " min")
  sets <- lapply(2:K, function(M) {          # for each M: the class combinations that occur, in blocks of genes
    s <- t(apply(pp$groupOrder[, seq_len(M), drop = FALSE], 1, sort)); key <- apply(s, 1, paste, collapse = " "); u <- unique(key); id <- match(key, u); cm <- s[match(u, key), , drop = FALSE]; storage.mode(cm) <- "integer"
    lapply(split(seq_along(u), ceiling(seq_along(u) / block)), function(b) { g <- which(id %in% b); list(g = g, comb = cm[b, , drop = FALSE], sub = match(id[g], b)) }) })
  jobs <- expand.grid(p = seq_len(NumPerm), M = seq_len(K - 1))
  one <- function(i) { yp <- y; for (b in sets[[jobs$M[i]]]) yp[b$g, ] <- P$shuffle_topm(y[b$g, , drop = FALSE], gid, NULL, b$comb, b$sub, seed + jobs$p[i] - 1)$y
    r <- P$OVESEGtstat(yp, group); list(r$tstat, as.integer(r$groupOrder)) }
  r <- mclapply(seq_len(nrow(jobs)), one, mc.cores = cores, mc.preschedule = TRUE); if (any(!sapply(r, is.list))) stop("a permutation failed: ", r[[which(!sapply(r, is.list))[1]]])
  idx <- unlist(lapply(seq_len(K - 1), function(m) c(0, which(jobs$M == m))))                      # the package puts the observed data first for each M
  tp <- vapply(idx, function(i) if (i == 0) st$tstat else r[[i]][[1]], numeric(nrow(y))); top <- vapply(idx, function(i) if (i == 0) as.integer(st$groupOrder) else r[[i]][[2]], integer(nrow(y))); rm(r)
  w <- pp$W[, rep(seq_len(K - 1), each = NumPerm + 1)]; pv <- numeric(nrow(y))
  for (M in seq_len(K)) { g <- which(pp$groupOrder[, 1] == M); if (!length(g)) next; q <- tp; q[top != M] <- -1; pv[g] <- P$pvalueWeightedEst(c(0, st$tstat[g]), q, w)[-1] }
  data.frame(class = levels(group)[pp$groupOrder[, 1]], tstat = st$tstat, p = pmin(1, pmax(0, pv * K)))
}
a <- commandArgs(TRUE)
if (a[1] == "check") {
  set.seed(1); g <- rep(LETTERS[1:6], c(20, 25, 30, 15, 22, 18)); y <- matrix(rnorm(300 * length(g)), 300) + rnorm(300) + (matrix(rnorm(300 * 6, sd = 0.8), 300) * rep(c(1, 0, .3), each = 100))[, match(g, LETTERS)]
  A <- suppressMessages(OVESEGtest(y, g, NumPerm = 30, BPPARAM = BiocParallel::SerialParam())); B <- suppressMessages(test(y, g, 30, 2, block = 7))
  cat(R.version.string, "| OVESEG", as.character(packageVersion("OVESEG")), "| limma", as.character(packageVersion("limma")), "| largest difference from OVESEGtest():", max(abs(A$pv.multiside - B$p)), "| p < 0.05:", sum(B$p < .05), "of", nrow(y), "\n")
} else {
  d <- a[1]; lab <- readLines(file.path(d, "labels.txt")); g <- readLines(file.path(d, "genes.txt")); con <- file(file.path(d, "X.bin"), "rb"); X <- matrix(readBin(con, "numeric", length(g) * length(lab), size = 4), nrow = length(g)); close(con)
  r <- cbind(gene = g, test(X, lab, as.integer(a[2]), as.integer(a[3]))); write.csv(r, file.path(d, "oveseg.csv.tmp"), row.names = FALSE); file.rename(file.path(d, "oveseg.csv.tmp"), file.path(d, "oveseg.csv"))
  cat("OK", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "min\n", file = stderr())
}
