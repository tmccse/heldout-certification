# Usage: Rscript run_multiclassPairs.R <folder> <ovr|ovo> <filter|train> <cores>
# ovr: one-vs-rest filter and scores (package default); ovo: one-vs-one filter and scores (package option for imbalanced or similar classes)
suppressPackageStartupMessages({library(multiclassPairs); library(switchBox); library(parallel)})
a <- commandArgs(TRUE); d <- a[1]; mode <- a[2]; step <- a[3]; cores <- as.integer(a[4]); K <- 50; t0 <- Sys.time()
lab <- readLines(file.path(d, "labels.txt")); g <- readLines(file.path(d, "genes.txt")); rds <- file.path(d, paste0("filter_", mode, ".rds"))
con <- file(file.path(d, "X.bin"), "rb"); X <- matrix(readBin(con, "numeric", length(g) * length(lab), size = 4), nrow = length(g)); close(con)   # genes x samples
rownames(X) <- g; colnames(X) <- paste0("s", seq_along(lab)); o <- ReadData(Data = X, Labels = lab, verbose = FALSE); rm(X)
if (step == "filter") {
  set.seed(2026)
  f <- filter_genes_TSP(o, filter = if (mode == "ovo") "one_vs_one" else "one_vs_rest", platform_wise = FALSE, featureNo = 1000, UpDown = TRUE, verbose = FALSE)
  saveRDS(f, paste0(rds, ".tmp")); file.rename(paste0(rds, ".tmp"), rds)
} else {
  f <- readRDS(rds); cls <- unique(lab)
  G <- f$OnevsrestScheme$filtered_genes; token <- head(G[[which.max(sapply(G, length))]], 30)
  one <- function(k) {          # the package trains all classes in one loop; here the other classes get a token gene list, so each process does the full work for one class only
    if (length(unique(G[[k]])) < 4) return(data.frame(class = character(), rank = integer(), a = character(), b = character(), score = numeric()))      # the package's own filter left too few genes: it cannot train this class
    h <- f; for (j in setdiff(cls, k)) h$OnevsrestScheme$filtered_genes[[j]] <- token
    m <- suppressMessages(train_one_vs_rest_TSP(o, h, k_range = K, include_pivot = FALSE, one_vs_one_scores = mode == "ovo", platform_wise_scores = FALSE, disjoint = TRUE, seed = 2026, verbose = FALSE))
    c <- m$classifiers[[k]]; t <- matrix(c$TSPs, ncol = 2); ok <- !is.na(t[, 1])      # the package pads short classifiers with NA
    data.frame(class = k, rank = seq_len(sum(ok)), a = t[ok, 1], b = t[ok, 2], score = as.numeric(c$score)[ok])
  }
  write.csv(data.frame(class = cls, genes = sapply(G[cls], function(x) length(unique(x)))), file.path(d, paste0("filter_", mode, "_genes.csv")), row.names = FALSE)
  r <- mclapply(cls, one, mc.cores = cores, mc.preschedule = FALSE); bad <- !sapply(r, is.data.frame)
  if (any(bad)) stop("failed classes: ", paste(cls[bad], collapse = ", "), " | ", as.character(r[[which(bad)[1]]]))
  write.csv(do.call(rbind, r), file.path(d, paste0("tsp_", mode, ".csv")), row.names = FALSE)
  writeLines(c(R.version.string, paste("multiclassPairs", packageVersion("multiclassPairs")), paste("switchBox", packageVersion("switchBox"))), file.path(d, "r_versions.txt"))
}
cat("OK", mode, step, round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "min\n", file = stderr())
