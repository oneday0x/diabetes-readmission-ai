# Independent check of eta squared and partial eta squared with R's aov().
# Run from the repository root:  Rscript scripts/eta_check.R
models <- c("LogReg", "EBM", "GradBoost", "RandomForest")
py <- read.csv("results/experiment1/eta_squared_4models.csv")
files <- sort(list.files("results/experiment1/matrices4", pattern = "\\.csv$", full.names = TRUE))
out <- data.frame()
for (f in files) {
  measure <- sub("\\.csv$", "", basename(f))
  m <- read.csv(f, check.names = FALSE)
  d <- data.frame(block = factor(rep(m[[1]], times = 4)),
                  model = factor(rep(models, each = nrow(m)), levels = models),
                  score = unlist(m[, models], use.names = FALSE))
  tab <- summary(aov(score ~ model + Error(block / model), data = d))
  ss_model <- tab[["Error: block:model"]][[1]][["Sum Sq"]][1]
  ss_error <- tab[["Error: block:model"]][[1]][["Sum Sq"]][2]
  ss_block <- tab[["Error: block"]][[1]][["Sum Sq"]][1]
  eta2  <- ss_model / (ss_model + ss_block + ss_error)
  peta2 <- ss_model / (ss_model + ss_error)
  row <- py[py$measure == measure, ]
  out <- rbind(out, data.frame(measure = measure, eta2_R = eta2, eta2_py = row$eta2,
                               partial_R = peta2, partial_py = row$partial_eta2,
                               max_abs_diff = max(abs(eta2 - row$eta2), abs(peta2 - row$partial_eta2))))
}
print(out, digits = 6, row.names = FALSE)
cat("\nLargest absolute difference between R and Python:", format(max(out$max_abs_diff), digits = 3), "\n")
