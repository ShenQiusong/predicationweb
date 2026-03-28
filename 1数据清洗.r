rm(list = ls())
options(stringsAsFactors = FALSE)

pkgs <- c("readxl", "dplyr", "mice", "writexl", "openxlsx")
to_install <- pkgs[!sapply(pkgs, requireNamespace, quietly = TRUE)]
if (length(to_install) > 0) install.packages(to_install, dependencies = TRUE)

library(readxl)
library(dplyr)
library(mice)
library(writexl)
library(openxlsx)

setwd("F:/咸鱼代写/平云分析900")
infile <- "data.xlsx"
sheet_name <- "DATA"

dat0 <- read_excel(infile, sheet = sheet_name)
cat_vars <- c("LOS", "gender", "smoking", "insurance")

dat <- dat0 %>%
  mutate(across(all_of(cat_vars), as.factor))

cont_vars <- setdiff(names(dat), c(cat_vars))
dat <-dat %>%
  mutate(across(all_of(cont_vars), as.numeric))

miss_rate <- sapply(dat, function(x) mean(is.na(x)))
drop_vars <- names(miss_rate[miss_rate > 0.4])

dat_f<- dat %>%
  select(-all_of(drop_vars))




set.seed(123)
imp1 <- mice(dat_f, m = 5, maxit = 50, method = 'pmm')

out_csv1 <- "imputed_data.csv"
df1 <- mice::complete(imp1, action = 1)

write.csv(df1,
          file = out_csv1,
          row.names = FALSE,
          fileEncoding = "UTF-8")