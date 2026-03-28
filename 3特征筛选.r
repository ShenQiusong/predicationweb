library(tidyverse)
library(Boruta)
library(ranger)
library(ggridges)
library(scales)
library(glue)

set.seed(250307)


setwd("F:/咸鱼代写/平云分析900")
file_in <- "imputed_data.csv"

df <- read.csv(file_in, stringsAsFactors = FALSE, check.names = FALSE)

df <- df %>% select(-any_of("dataset"))


train_prop <- 0.8

bak_file <- "imputed_data_backup_before_split.csv"
file.copy(file_in, bak_file, overwrite = TRUE)

df2 <- df %>%
  mutate(
    .row_id = row_number(),
    .los_strata = as.character(LOS)   
  )

train_ids <- df2 %>%
  group_by(.los_strata) %>%
  summarise(
    ids = list(sample(.row_id, size = max(1, floor(n() * train_prop)))),
    .groups = "drop"
  ) %>%
  unnest(ids) %>%
  pull(ids)

df_with_split <- df2 %>%
  mutate(dataset = if_else(.row_id %in% train_ids, "train", "test")) %>%
  select(dataset, everything(), -.row_id, -.los_strata)

write.csv(df_with_split, file_in, row.names = FALSE)


train_df <- df_with_split %>% filter(dataset == "train") %>% select(-dataset)
test_df  <- df_with_split %>% filter(dataset == "test")  %>% select(-dataset)

train_df$LOS <- as.factor(train_df$LOS)
test_df$LOS  <- as.factor(test_df$LOS)

cat_vars <- c("gender", "smoking", "insurance")
for (v in cat_vars) {
  all_levels <- sort(unique(df_with_split[[v]]))
  train_df[[v]] <- factor(train_df[[v]], levels = all_levels)
  test_df[[v]]  <- factor(test_df[[v]],  levels = all_levels)
}

cat("\n===== Train/Test Split (Stratified by LOS) =====\n")
cat("Train n =", nrow(train_df), " | Test n =", nrow(test_df), "\n\n")
cat("Train LOS distribution:\n"); print(prop.table(table(train_df$LOS)))
cat("\nTest LOS distribution:\n");  print(prop.table(table(test_df$LOS)))


boruta_selection <- Boruta(
  LOS ~ .,
  data = train_df,
  pValue = 0.01,
  mcAdj = TRUE,
  maxRuns = 51,
  doTrace = 3,
  holdHistory = TRUE,
  getImp = getImpRfZ
)


selected_confirmed <- getSelectedAttributes(boruta_selection, withTentative = FALSE)
selected_not_rejected <- names(boruta_selection$finalDecision)[
  boruta_selection$finalDecision %in% c("Confirmed", "Tentative")
]

write.csv(data.frame(feature = selected_confirmed),
          "boruta_selected_confirmed.csv", row.names = FALSE)
write.csv(data.frame(feature = selected_not_rejected),
          "boruta_selected_not_rejected.csv", row.names = FALSE)


features_decision <- enframe(
  boruta_selection$finalDecision,
  name = "feature",
  value = "decision"
)

shadow_decision <- tibble(
  feature = c("shadowMax", "shadowMean", "shadowMin"),
  decision = "Shadow"
)

all_decision <- bind_rows(features_decision, shadow_decision)

imp_history <- as_tibble(boruta_selection$ImpHistory) %>%
  mutate(iter = row_number(), .before = 1) %>%
  pivot_longer(
    cols = -iter,
    names_to = "feature",
    values_to = "importance"
  ) %>%
  filter(is.finite(importance)) %>%
  left_join(all_decision, by = "feature") %>%
  mutate(decision = factor(decision, levels = c("Confirmed", "Tentative", "Rejected", "Shadow")))

feature_order <- imp_history %>%
  summarise(median_imp = median(importance, na.rm = TRUE), .by = feature) %>%
  arrange(median_imp) %>%
  pull(feature)


p <- ggplot(
  imp_history,
  aes(
    x = importance,
    y = factor(feature, levels = feature_order),
    fill = decision
  )
) +
  geom_density_ridges_gradient(
    scale = 2.5,
    rel_min_height = 0.01,
    linewidth = 0
  ) +
  stat_summary(
    fun = median,
    geom = "point",
    shape = 21,
    size = 2,
    alpha = 0.8
  ) +
  scale_fill_manual(
    values = c(
      "Confirmed" = alpha("#02BBC1", 0.6),
      "Tentative" = alpha("#FFC107", 0.6),
      "Rejected"  = alpha("#E53935", 0.6),
      "Shadow"    = alpha("#757575", 0.6)
    )
  ) +
  scale_x_continuous(breaks = breaks_width(2)) +
  labs(
    title = glue(
      "Boruta Feature Importance (Outcome: LOS, pValue: {boruta_selection$pValue}, Iterations: {nrow(boruta_selection$ImpHistory)})\nTrain/Test split stored in imputed_data.csv column: dataset"
    ),
    x = "Importance (Z-Score)",
    y = "Features",
    fill = "Decision"
  ) +
  theme_bw() +
  theme(
    legend.position = "right",
    panel.spacing = grid::unit(0.1, "lines"),
    axis.text = element_text(size = 12),
    axis.title = element_text(size = 14),
    legend.text = element_text(size = 12),
    legend.title = element_text(size = 14)
  )

print(p)


ggsave("boruta_importance_ridge.pdf", p, device = cairo_pdf, width = 9, height = 7, units = "in")
