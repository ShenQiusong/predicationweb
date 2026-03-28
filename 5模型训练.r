rm(list = ls())
set.seed(20260128)

# =========================================================
# 0) Packages
# =========================================================
req_pkgs <- c(
  "data.table","dplyr","stringr",
  "recipes","pROC","ggplot2",
  "rpart","glmnet","kknn",
  "ranger","xgboost","e1071","nnet",
  "shapviz","ggExtra"
)

load_or_install <- function(pkgs){
  for(p in pkgs){
    if(!requireNamespace(p, quietly = TRUE)){
      install.packages(p, dependencies = TRUE)
    }
    suppressPackageStartupMessages(library(p, character.only = TRUE))
  }
}
load_or_install(req_pkgs)

if(!requireNamespace("lightgbm", quietly = TRUE)){
  stop("Package 'lightgbm' is not installed. Please install lightgbm first, then re-run this script.")
}
suppressPackageStartupMessages(library(lightgbm))

feature_path <- "F:/鍜搁奔浠ｅ啓/骞充簯鍒嗘瀽900/boruta_selected_not_rejected.csv"

in_path <- "F:/咸鱼代写/平云分析900/imputed_data.csv"
out_dir <- "F:/咸鱼代写/平云分析900/ml_outputs"
feature_path <- file.path(dirname(in_path), "boruta_selected_not_rejected.csv")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)


df <- data.table::fread(in_path, stringsAsFactors = FALSE, check.names = FALSE)

if(!file.exists(feature_path)){
  stop("Feature list not found: boruta_selected_not_rejected.csv. Re-run 3特征筛选.r first.")
}
selected_features <- data.table::fread(feature_path, stringsAsFactors = FALSE, check.names = FALSE)[["feature"]]
selected_features <- unique(stats::na.omit(selected_features))
if(length(selected_features) == 0){
  stop("boruta_selected_not_rejected.csv does not contain any features.")
}

missing_features <- setdiff(selected_features, names(df))
if(length(missing_features) > 0){
  stop(sprintf(
    "Selected features missing in imputed_data.csv: %s",
    paste(missing_features, collapse = ", ")
  ))
}

keep_cols <- c("dataset", "LOS", selected_features)
df <- df[, ..keep_cols]

cat_vars <- intersect(c("gender", "smoking", "insurance"), selected_features)
for (v in cat_vars) df[[v]] <- as.factor(df[[v]])

message("Modeling with Boruta not-rejected features: ", paste(selected_features, collapse = ", "))

train_df <- df %>% dplyr::filter(dataset == "train") %>% dplyr::select(-dataset)
test_df  <- df %>% dplyr::filter(dataset == "test")  %>% dplyr::select(-dataset)

train_df$LOS <- as.factor(train_df$LOS)
test_df$LOS  <- as.factor(test_df$LOS)
all_levels <- union(levels(train_df$LOS), levels(test_df$LOS))
train_df$LOS <- factor(train_df$LOS, levels = all_levels)
test_df$LOS  <- factor(test_df$LOS,  levels = all_levels)

pos_class <- levels(train_df$LOS)[2]
neg_class <- levels(train_df$LOS)[1]


rec <- recipes::recipe(LOS ~ ., data = train_df) %>%
  recipes::step_zv(all_predictors()) %>%
  recipes::step_dummy(all_nominal(), -all_outcomes()) %>%
  recipes::step_normalize(all_numeric(), -all_outcomes())

rec_prep <- recipes::prep(rec, training = train_df, retain = TRUE)

train_baked <- recipes::bake(rec_prep, new_data = train_df)
test_baked  <- recipes::bake(rec_prep, new_data = test_df)

train_y <- train_baked$LOS
test_y  <- test_baked$LOS

train_x_df <- train_baked %>% dplyr::select(-LOS)
test_x_df  <- test_baked  %>% dplyr::select(-LOS)

train_x_mat <- as.matrix(train_x_df)
test_x_mat  <- as.matrix(test_x_df)

y_train_num <- ifelse(train_y == pos_class, 1, 0)
y_test_num  <- ifelse(test_y  == pos_class, 1, 0)


model_names <- c("LR","DT","ENet","KNN","LightGBM","RF","XGBoost","SVM","SHLNN")

PAL_MODELS <- c(
  "#1F77B4","#FF7F0E","#2CA02C","#D62728","#9467BD",
  "#8C564B","#E377C2","#7F7F7F","#BCBD22","#17BECF",
  "#4E79A7","#F28E2B"
)

PAL_LOS <- c("#4E79A7","#F28E2B","#59A14F","#E15759","#B07AA1","#9C755F","#76B7B2","#EDC949")

THEME_BASE <- function(){
  ggplot2::theme_bw(base_size = 12) +
    ggplot2::theme(
      plot.title = ggplot2::element_text(hjust = 0.5, face = "bold"),
      legend.title = ggplot2::element_blank(),
      legend.position = "right",
      panel.grid.minor = ggplot2::element_blank()
    )
}

apply_model_palette <- function(p){
  vals <- setNames(PAL_MODELS[seq_along(model_names)], model_names)
  p + THEME_BASE() +
    ggplot2::scale_color_manual(values = vals) +
    ggplot2::scale_fill_manual(values  = vals)
}

apply_los_palette <- function(p, los_levels){
  vals <- PAL_LOS[seq_along(los_levels)]
  names(vals) <- los_levels
  p + THEME_BASE() +
    ggplot2::scale_color_manual(values = vals) +
    ggplot2::scale_fill_manual(values  = vals)
}


calc_metrics <- function(y_true_factor, prob_pos, threshold = 0.5){
  y_true_factor <- droplevels(y_true_factor)
  y_true <- ifelse(y_true_factor == pos_class, 1, 0)

  pred <- ifelse(prob_pos >= threshold, 1, 0)
  TP <- sum((pred==1) & (y_true==1))
  TN <- sum((pred==0) & (y_true==0))
  FP <- sum((pred==1) & (y_true==0))
  FN <- sum((pred==0) & (y_true==1))

  acc  <- (TP + TN) / (TP + TN + FP + FN)
  sens <- ifelse((TP + FN) == 0, NA, TP / (TP + FN))
  spec <- ifelse((TN + FP) == 0, NA, TN / (TN + FP))
  recall <- sens

  roc_obj <- pROC::roc(y_true, prob_pos, quiet = TRUE, direction = "<")
  auc <- as.numeric(pROC::auc(roc_obj))
  ci <- as.numeric(pROC::ci.auc(roc_obj, conf.level = 0.95, method = "delong"))
  auc_ci_str <- sprintf("%.3f (%.3f-%.3f)", auc, ci[1], ci[3])

  list(
    Accuracy = acc,
    Sensitivity = sens,
    Specificity = spec,
    Recall = recall,
    AUC = auc,
    AUC_CI = auc_ci_str,
    roc_obj = roc_obj
  )
}

roc_to_df <- function(roc_obj, model_name){
  data.frame(
    Model = model_name,
    FPR = 1 - roc_obj$specificities,
    TPR = roc_obj$sensitivities
  )
}

calibration_df <- function(y_true_factor, prob_pos, model_name, n_bins = 10){
  y_true <- ifelse(y_true_factor == pos_class, 1, 0)
  qs <- unique(stats::quantile(prob_pos, probs = seq(0, 1, length.out = n_bins + 1), na.rm = TRUE))
  if(length(qs) < 3){
    qs <- seq(min(prob_pos, na.rm = TRUE), max(prob_pos, na.rm = TRUE), length.out = n_bins + 1)
  }
  bin <- cut(prob_pos, breaks = qs, include.lowest = TRUE, labels = FALSE)
  d <- data.frame(y = y_true, p = prob_pos, bin = bin)
  d %>%
    dplyr::group_by(bin) %>%
    dplyr::summarise(
      mean_pred = mean(p, na.rm = TRUE),
      obs_rate  = mean(y, na.rm = TRUE),
      n = dplyr::n(),
      .groups = "drop"
    ) %>%
    dplyr::mutate(Model = model_name)
}


pred_train <- list()
pred_test  <- list()

lr_fit <- glm(LOS ~ ., data = train_baked, family = binomial())
pred_train[["LR"]] <- as.numeric(predict(lr_fit, newdata = train_baked, type = "response"))
pred_test[["LR"]]  <- as.numeric(predict(lr_fit, newdata = test_baked,  type = "response"))

dt_fit <- rpart::rpart(LOS ~ ., data = train_baked, method = "class")
dt_prob_train <- predict(dt_fit, newdata = train_baked, type = "prob")
dt_prob_test  <- predict(dt_fit, newdata = test_baked,  type = "prob")
pred_train[["DT"]] <- as.numeric(dt_prob_train[, pos_class])
pred_test[["DT"]]  <- as.numeric(dt_prob_test[,  pos_class])

enet_cv <- glmnet::cv.glmnet(
  x = train_x_mat, y = y_train_num,
  family = "binomial", alpha = 0.5,
  nfolds = 5, type.measure = "auc"
)
pred_train[["ENet"]] <- as.numeric(predict(enet_cv, newx = train_x_mat, s = "lambda.min", type = "response"))
pred_test[["ENet"]]  <- as.numeric(predict(enet_cv, newx = test_x_mat,  s = "lambda.min", type = "response"))

k_val <- 15
dist_val <- 2
kernel_val <- "optimal"

knn_model_train <- kknn::kknn(
  LOS ~ ., train = train_baked, test = train_baked,
  k = k_val, distance = dist_val, kernel = kernel_val
)
pred_train[["KNN"]] <- as.numeric(fitted(knn_model_train))

knn_model_test <- kknn::kknn(
  LOS ~ ., train = train_baked, test = test_baked,
  k = k_val, distance = dist_val, kernel = kernel_val
)
pred_test[["KNN"]] <- as.numeric(fitted(knn_model_test))

dtrain_lgb <- lightgbm::lgb.Dataset(data = train_x_mat, label = y_train_num)
params_lgb <- list(
  objective = "binary",
  metric = "auc",
  learning_rate = 0.05,
  num_leaves = 31,
  feature_fraction = 0.9,
  bagging_fraction = 0.9,
  bagging_freq = 1,
  min_data_in_leaf = 20
)
lgb_fit <- lightgbm::lgb.train(
  params = params_lgb,
  data = dtrain_lgb,
  nrounds = 500,
  verbose = -1
)
pred_train[["LightGBM"]] <- as.numeric(predict(lgb_fit, train_x_mat))
pred_test[["LightGBM"]]  <- as.numeric(predict(lgb_fit, test_x_mat))

rf_fit <- ranger::ranger(
  LOS ~ ., data = train_baked,
  probability = TRUE,
  num.trees = 500,
  mtry = max(1, floor(sqrt(ncol(train_x_df))))
)
rf_prob_train <- predict(rf_fit, data = train_baked)$predictions
rf_prob_test  <- predict(rf_fit, data = test_baked)$predictions
pred_train[["RF"]] <- as.numeric(rf_prob_train[, pos_class])
pred_test[["RF"]]  <- as.numeric(rf_prob_test[,  pos_class])

dtrain_xgb <- xgboost::xgb.DMatrix(data = train_x_mat, label = y_train_num)
dtest_xgb  <- xgboost::xgb.DMatrix(data = test_x_mat,  label = y_test_num)

params_xgb <- list(
  objective = "binary:logistic",
  eval_metric = "auc",
  eta = 0.05,
  max_depth = 5,
  subsample = 0.9,
  colsample_bytree = 0.9,
  min_child_weight = 1
)

xgb_fit <- xgboost::xgb.train(
  params = params_xgb,
  data = dtrain_xgb,
  nrounds = 600,
  verbose = 0
)
pred_train[["XGBoost"]] <- as.numeric(predict(xgb_fit, dtrain_xgb))
pred_test[["XGBoost"]]  <- as.numeric(predict(xgb_fit, dtest_xgb))

svm_fit <- e1071::svm(
  LOS ~ ., data = train_baked,
  kernel = "radial",
  probability = TRUE,
  cost = 1,
  gamma = 1 / ncol(train_x_df)
)
svm_pred_train <- predict(svm_fit, newdata = train_baked, probability = TRUE)
svm_prob_train <- attr(svm_pred_train, "probabilities")
pred_train[["SVM"]] <- as.numeric(svm_prob_train[, pos_class])

svm_pred_test <- predict(svm_fit, newdata = test_baked, probability = TRUE)
svm_prob_test <- attr(svm_pred_test, "probabilities")
pred_test[["SVM"]] <- as.numeric(svm_prob_test[, pos_class])

shlnn_fit <- nnet::nnet(
  LOS ~ ., data = train_baked,
  size = 5,
  decay = 1e-4,
  maxit = 400,
  trace = FALSE
)
raw_train <- as.numeric(predict(shlnn_fit, newdata = train_baked, type = "raw"))
raw_test  <- as.numeric(predict(shlnn_fit, newdata = test_baked,  type = "raw"))
if(levels(train_baked$LOS)[2] == pos_class){
  pred_train[["SHLNN"]] <- raw_train
  pred_test[["SHLNN"]]  <- raw_test
} else {
  pred_train[["SHLNN"]] <- 1 - raw_train
  pred_test[["SHLNN"]]  <- 1 - raw_test
}


perf_train <- lapply(model_names, function(m){
  met <- calc_metrics(train_y, pred_train[[m]], threshold = 0.5)
  data.frame(
    Model = m,
    Accuracy = met$Accuracy,
    Sensitivity = met$Sensitivity,
    Specificity = met$Specificity,
    Recall = met$Recall,
    `ROC-AUC (95% CI)` = met$AUC_CI,
    stringsAsFactors = FALSE
  )
}) %>% dplyr::bind_rows()

perf_test <- lapply(model_names, function(m){
  met <- calc_metrics(test_y, pred_test[[m]], threshold = 0.5)
  data.frame(
    Model = m,
    Accuracy = met$Accuracy,
    Sensitivity = met$Sensitivity,
    Specificity = met$Specificity,
    Recall = met$Recall,
    `ROC-AUC (95% CI)` = met$AUC_CI,
    stringsAsFactors = FALSE
  )
}) %>% dplyr::bind_rows()

write.csv(perf_train, file.path(out_dir, "Performance_metrics_9_models_TRAIN.csv"),
          row.names = FALSE, fileEncoding = "UTF-8")
write.csv(perf_test,  file.path(out_dir, "Performance_metrics_9_models_TEST.csv"),
          row.names = FALSE, fileEncoding = "UTF-8")


build_roc_plot <- function(y_factor, pred_list, split_name){
  roc_df <- dplyr::bind_rows(lapply(model_names, function(m){
    roc_obj <- calc_metrics(y_factor, pred_list[[m]], threshold = 0.5)$roc_obj
    roc_to_df(roc_obj, m)
  }))

  p <- ggplot2::ggplot(roc_df, ggplot2::aes(x = FPR, y = TPR, color = Model)) +
    ggplot2::geom_line(linewidth = 1.0) +
    ggplot2::geom_abline(slope = 1, intercept = 0, linetype = 2, linewidth = 0.6) +
    ggplot2::coord_equal() +
    ggplot2::labs(
      title = paste0("ROC Curves (", split_name, ")"),
      x = "False Positive Rate (1 - Specificity)",
      y = "True Positive Rate (Sensitivity)"
    )

  apply_model_palette(p)
}

p_roc_train <- build_roc_plot(train_y, pred_train, "TRAIN")
p_roc_test  <- build_roc_plot(test_y,  pred_test,  "TEST")

ggplot2::ggsave(filename = file.path(out_dir, "ROC_TRAIN.png"),
                plot = p_roc_train, width = 8, height = 6, dpi = 400)
ggplot2::ggsave(filename = file.path(out_dir, "ROC_TEST.png"),
                plot = p_roc_test,  width = 8, height = 6, dpi = 400)

build_cal_plot <- function(y_factor, pred_list, split_name, n_bins = 5){
  cal_df <- dplyr::bind_rows(lapply(model_names, function(m){
    calibration_df(y_factor, pred_list[[m]], m, n_bins = n_bins)
  }))

  p <- ggplot2::ggplot(cal_df, ggplot2::aes(x = mean_pred, y = obs_rate, color = Model)) +
    ggplot2::geom_line(linewidth = 1.0) +
    ggplot2::geom_point(size = 2) +
    ggplot2::geom_abline(slope = 1, intercept = 0, linetype = 2, linewidth = 0.6) +
    ggplot2::coord_equal(xlim = c(0,1), ylim = c(0,1)) +
    ggplot2::labs(
      title = paste0("Calibration Curves (", split_name, ")"),
      x = "Mean Predicted Probability",
      y = "Observed Event Rate"
    )

  apply_model_palette(p)
}

p_cal_train <- build_cal_plot(train_y, pred_train, "TRAIN", n_bins = 5)
p_cal_test  <- build_cal_plot(test_y,  pred_test,  "TEST",  n_bins = 5)

ggplot2::ggsave(filename = file.path(out_dir, "Calibration_TRAIN.png"),
                plot = p_cal_train, width = 8, height = 6, dpi = 400)
ggplot2::ggsave(filename = file.path(out_dir, "Calibration_TEST.png"),
                plot = p_cal_test,  width = 8, height = 6, dpi = 400)


shap_dir <- file.path(out_dir, "SHAP_LightGBM")
dir.create(shap_dir, showWarnings = FALSE, recursive = TRUE)
unlink(file.path(shap_dir, "SHAP_importance_bar.png"), force = TRUE)
unlink(file.path(shap_dir, "SHAP_beeswarm_continuous.png"), force = TRUE)
unlink(file.path(shap_dir, "ForcePlot_A_Death.png"), force = TRUE)
unlink(file.path(shap_dir, "ForcePlot_B_Survival.png"), force = TRUE)
unlink(file.path(shap_dir, "Categorical_Boxplots_by_LOS"), recursive = TRUE, force = TRUE)
unlink(file.path(shap_dir, "Univariate_SHAP_Continuous_MarginalHist"), recursive = TRUE, force = TRUE)

shap_contrib <- predict(lgb_fit, train_x_mat, type = "contrib")
if (is.null(dim(shap_contrib))) {
  shap_contrib <- matrix(
    shap_contrib,
    nrow = nrow(train_x_mat),
    ncol = ncol(train_x_mat) + 1,
    byrow = TRUE
  )
}

shap_values <- shap_contrib[, -ncol(shap_contrib), drop = FALSE]
base_value  <- shap_contrib[,  ncol(shap_contrib)]
colnames(shap_values) <- colnames(train_x_mat)

sv <- shapviz::shapviz(
  shap_values,
  X = as.data.frame(train_x_mat),
  baseline = base_value[1]
)

p_imp <- shapviz::sv_importance(sv, kind = "bar") +
  THEME_BASE() +
  ggplot2::geom_col(fill = PAL_MODELS[1])

ggplot2::ggsave(
  filename = file.path(shap_dir, "SHAP_importance_bar.png"),
  plot = p_imp, width = 9, height = 6, dpi = 400
)

is_dummy_of_cat <- function(feat, cats){
  if(length(cats) == 0) return(FALSE)
  any(sapply(cats, function(v) startsWith(feat, paste0(v, "_"))))
}
cat_dummy_cols <- colnames(train_x_mat)[sapply(colnames(train_x_mat), is_dummy_of_cat, cats = cat_vars)]
cont_cols <- setdiff(colnames(train_x_mat), cat_dummy_cols)

if(length(cont_cols) > 0){
  sv_cont <- shapviz::shapviz(
    shap_values[, cont_cols, drop = FALSE],
    X = as.data.frame(train_x_mat)[, cont_cols, drop = FALSE],
    baseline = base_value[1]
  )

  p_bee <- shapviz::sv_importance(sv_cont, kind = "beeswarm") +
    THEME_BASE() +
    ggplot2::scale_color_gradient(low = "#4E79A7", high = "#E15759")

  ggplot2::ggsave(
    filename = file.path(shap_dir, "SHAP_beeswarm_continuous.png"),
    plot = p_bee, width = 10, height = 7, dpi = 400
  )
} else {
  message("Skip continuous SHAP beeswarm: no continuous features after selection.")
}

catbox_dir <- file.path(shap_dir, "Categorical_Boxplots_by_LOS")
dir.create(catbox_dir, showWarnings = FALSE, recursive = TRUE)

train_y_factor <- droplevels(train_y)
los_levels <- levels(train_y_factor)

get_dummy_cols <- function(cat_var, all_cols){
  all_cols[startsWith(all_cols, paste0(cat_var, "_"))]
}

for(v in cat_vars){
  cols <- get_dummy_cols(v, colnames(shap_values))
  if(length(cols) == 0){
    message("Skip categorical var (no dummy cols found): ", v)
    next
  }

  shap_abs_sum <- rowSums(abs(shap_values[, cols, drop = FALSE]))
  dd <- data.frame(
    LOS = train_y_factor,
    SHAP_abs_sum = shap_abs_sum
  )

  p_cat <- ggplot2::ggplot(dd, ggplot2::aes(x = LOS, y = SHAP_abs_sum, fill = LOS)) +
    ggplot2::geom_boxplot(outlier.alpha = 0.25) +
    ggplot2::labs(
      title = paste0("Categorical SHAP impact (|SHAP| sum): ", v, " (Train)"),
      x = "LOS",
      y = "Sum of |SHAP| across dummy levels"
    ) +
    ggplot2::theme(legend.position = "none")

  p_cat <- apply_los_palette(p_cat, los_levels)

  ggplot2::ggsave(
    filename = file.path(catbox_dir, paste0("CAT_BOX_", v, "_by_LOS.png")),
    plot = p_cat, width = 7.2, height = 5.2, dpi = 350
  )
}

uni_dir <- file.path(shap_dir, "Univariate_SHAP_Continuous_MarginalHist")
dir.create(uni_dir, showWarnings = FALSE, recursive = TRUE)

X_cont <- as.data.frame(train_x_mat)[, cont_cols, drop = FALSE]

make_shap_uni_plot <- function(feat){
  dd <- data.frame(
    x = X_cont[[feat]],
    shap = shap_values[, feat],
    LOS = train_y_factor
  )

  p <- ggplot2::ggplot(dd, ggplot2::aes(x = x, y = shap, color = LOS)) +
    ggplot2::geom_hline(yintercept = 0, linewidth = 0.4, alpha = 0.6) +
    ggplot2::geom_point(alpha = 0.65, size = 1.05) +
    ggplot2::geom_smooth(
      method = "loess", se = TRUE,
      color = PAL_MODELS[2], linewidth = 1.0,
      inherit.aes = FALSE,
      ggplot2::aes(x = x, y = shap)
    ) +
    ggplot2::labs(
      title = paste0("SHAP dependence: ", feat, " (Train)"),
      x = feat,
      y = "SHAP"
    ) +
    ggplot2::theme(legend.position = "bottom")

  p <- apply_los_palette(p, los_levels)

  ggExtra::ggMarginal(
    p,
    type = "histogram",
    margins = "both",
    bins = 30
  )
}

if(length(cont_cols) == 0){
  message("Skip univariate SHAP plots: no continuous features after selection.")
} else {
  for(feat in cont_cols){
    pm <- make_shap_uni_plot(feat)
    ggplot2::ggsave(
      filename = file.path(uni_dir, paste0("SHAP_UNI_", feat, ".png")),
      plot = pm, width = 9.6, height = 7.2, dpi = 350
    )
  }
}

p_train_lgb <- pred_train[["LightGBM"]]
idx_death <- which.max(p_train_lgb)
idx_surv  <- which.min(p_train_lgb)

p_force_death <- shapviz::sv_force(sv, row_id = idx_death, show_values = TRUE) + THEME_BASE()
p_force_surv  <- shapviz::sv_force(sv, row_id = idx_surv,  show_values = TRUE) + THEME_BASE()

ggplot2::ggsave(file.path(shap_dir, "ForcePlot_A_Death.png"),
                p_force_death, width = 12, height = 3.2, dpi = 400)
ggplot2::ggsave(file.path(shap_dir, "ForcePlot_B_Survival.png"),
                p_force_surv,  width = 12, height = 3.2, dpi = 400)

