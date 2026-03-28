rm(list = ls())
options(stringsAsFactors = FALSE)
library(tableone)

setwd("F:/咸鱼代写/平云分析900")
df<-read.csv("imputed_data.csv",header = T,stringsAsFactors = F)

df$LOS<-as.factor(df$LOS)
cat_vars <- c("gender", "smoking", "insurance")

for (v in cat_vars) {
  df[[v]] <- as.factor(df[[v]])
}
vars<-setdiff(colnames(df),c("LOS"))

tab1<-CreateTableOne(vars = vars, strata = "LOS", data = df, factorVars = cat_vars, addOverall = TRUE)

cont_vars <- setdiff(vars, cat_vars)

skew_scores <- sapply(cont_vars, function(v) {
  x <- df[[v]]
  abs(mean(x, na.rm = TRUE) - median(x, na.rm = TRUE)) / sd(x, na.rm = TRUE)
})

nonnormal_vars <- names(skew_scores[skew_scores > 0.3])

print(tab1, nonnormal = nonnormal_vars, showAllLevels = TRUE, formatOptions = list(big.mark = ","))

write.csv(print(tab1, nonnormal = nonnormal_vars, showAllLevels = TRUE, formatOptions = list(big.mark = ",")), 
          file = "Table1.csv")