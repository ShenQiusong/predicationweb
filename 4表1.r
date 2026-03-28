rm(list = ls())
options(stringsAsFactors = FALSE)
library(tableone)

setwd("F:/咸鱼代写/平云分析900")
df<-read.csv("imputed_data.csv",header = T,stringsAsFactors = F)

df$dataset<-as.factor(df$dataset)
cat_vars <- c("gender", "smoking", "insurance")

for (v in cat_vars) {
  df[[v]] <- as.factor(df[[v]])
}
vars<-setdiff(colnames(df),c("dataset"))

tab1<-CreateTableOne(vars = vars, strata = "dataset", data = df, factorVars = cat_vars, addOverall = TRUE)

cont_vars <- setdiff(vars, cat_vars)

skew_scores <- sapply(cont_vars, function(v) {
  x <- df[[v]]
  abs(mean(x, na.rm = TRUE) - median(x, na.rm = TRUE)) / sd(x, na.rm = TRUE)
})

nonnormal_vars <- names(skew_scores[skew_scores > 0.3])

tab2 <- print(
  tab1,
  nonnormal = nonnormal_vars,
  showAllLevels = TRUE,
  formatOptions = list(big.mark = ","),
  quote = FALSE,
  noSpaces = TRUE,
  printToggle = FALSE
)

tab2_df <- data.frame(Variable = rownames(tab2), tab2, row.names = NULL, check.names = FALSE)
colnames(tab2_df) <- make.unique(colnames(tab2_df), sep = "_")

print(tab2)
write.csv(tab2_df, file = "Table2.csv", row.names = FALSE, fileEncoding = "UTF-8")
