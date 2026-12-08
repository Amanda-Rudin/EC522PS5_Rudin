library(tidyverse)
library(fpp3)
library(glmnet)
library(ranger)
library(xgboost)
library(fredr)
library(pROC)
#2.1a
fm <- read_csv("data/fredmd_transformed.csv", show_col_types = FALSE)
dim(fm)

fm_u <- fm |>
  mutate(y_next = lead(UNRATE)) |>     # next month's change in the unemployment rate
  filter(!is.na(y_next))

X <- fm_u |> select(-date, -y_next) |> as.matrix()   # predictors: all series this month
y <- fm_u$y_next                                     # target: next month's change

train <- fm_u$date < as.Date("1979-12-01")                                     # 1960-1979
val   <- fm_u$date >= as.Date("1979-12-01") & fm_u$date < as.Date("1989-12-01") # 1980-1989

X_train <- X[train, ]
y_train <- y[train]
X_val   <- X[val, ]
y_val   <- y[val]
#2.1b
mean(y_train)
mean(y_val)
#the means are very close to zero. These means tell us that the level of unemployment was increasing on average in the training sample (mean 0.0025) and was decreasing on average in the val sample (mean -0.005). These means also tell us that there was very little change on average across both samples.
#2.2
grid <- 10^seq(2, -3, length.out = 60)

fit_lasso <- glmnet(X_train, y_train, alpha = 1, lambda = grid)
fit_ridge <- glmnet(X_train, y_train, alpha = 0, lambda = grid)

validation <- bind_rows(
  tibble(method = "Lasso", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_lasso, X_val))^2))),
  tibble(method = "Ridge", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_ridge, X_val))^2))))

ggplot(validation, aes(lambda, rmse, color = method)) +
  geom_line() +
  scale_x_log10() +
  labs(title = "Validation RMSE, 1980-1989",
       x = "lambda (log scale)", y = "RMSE", color = NULL) +
  theme_minimal()

lam_lasso <- grid[which.min(validation$rmse[validation$method == "Lasso"])]
lam_ridge <- grid[which.min(validation$rmse[validation$method == "Ridge"])]
c(lasso = lam_lasso, ridge = lam_ridge)

#Lasso chooses lamba = 0.0126, ridge chooses lambda = 0.2868. For lasso and ridge, when lambda is small the rmse is high For both, the rmse hits a minimum as lambda increases, and then eventually rises again as lambda get larger (but for lasso rmse hits a maximum at a certain point and levels off after than). The rmse is high on the lower end of lambda because with no penalty the models are similar to an OLS regression, where iwth 121 predictors and only 237 training months overfitting is likely to happen. Rmse is high on the high end of lambda because a huge penalty pushes coefficients towards 0, so you end up with simply just the intercept. This shows the tradeoff between variance and bias (small lambda = low bias but high variance and overfitting, large lambda = low variance but high bias and underfitting). 
#2.3
first <- fm_u$date < as.Date("1989-12-01")
b <- coef(glmnet(X[first, ], y[first], alpha = 1, lambda = grid), s = lam_lasso)

kept <- tibble(series = rownames(b), beta = b[, 1]) |>
  filter(series != "(Intercept)", beta != 0) |>
  arrange(desc(abs(beta)))

kept
nrow(kept)
#Lasso keeps 19 of the series. The 5 largest are USTPU, NDMANEMP, IPMAT, HOUSTW, and CUSR0000SAS. These are trade/transport/utilities employees (change in log), all employees: nondurable goods(change in log), IP:materials (change in log), housing starts west (log), and CPI: services (second diff of log). The signs make sense - when employees in trade/transpot/etc go up this month unemp goes down next month,the monthly growth in the # of people working in nondurable goods lowers the unemp rate next month, the amount of steel/etc made this month lowers the amount of unemp next month (this signals jobs and a strong economy if higher), houses being built this month also shows lower unemp next month because more people are being employed to build houses. The sign on inflation in services is counterintuitive (inflation and unemp usually move opposite to each other), ehich may reflect this being noise.. UNRATE is not among this list, which shows that the other predictors capture similar information.

