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
#2.4
origins <- which(fm_u$date >= as.Date("1989-12-01"))
own <- X[, "UNRATE"]           # this month's change in unemployment, for the AR(1)

e_ar <- e_ridge <- e_lasso <- n_kept <- numeric(length(origins))
for (j in seq_along(origins)) {
  T <- origins[j]
  tr <- 1:(T - 1)               # rows in this training sample
  e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
  f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
  f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
  e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam_ridge)
  e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam_lasso)
  n_kept[j] <- sum(coef(f_l, s = lam_lasso)[-1] != 0)
}

unrate_results <- tibble(
  Model = c("AR(1)", "Ridge", "Lasso"),
  RMSE = sqrt(c(mean(e_ar^2), mean(e_ridge^2), mean(e_lasso^2))),
  MAE = c(mean(abs(e_ar)), mean(abs(e_ridge)), mean(abs(e_lasso))))
unrate_results
#2.4 a
#There are 360 forecasts in this horse race per model - 30 years, 12 months each. The Lasso forecasts best with the lower RMSE and MAE. It reduces the RMSE by 10.5% relative to the AR(1). 
#Need table for qmd
unrate_results |> knitr::kable(digits = 3)
#2.4b
forecast::dm.test(e_ar, e_lasso, h = 1, power = 2)

#With a p-value of 0.0001697, or essentially 0, at the 95% level we reject H0 that the tests are equally accurate. Since the DM stat is positive we conclude that the AR is less accurate, as it has larger errors.

#2.4c
kept_df <- tibble(date = fm_u$date[origins], n_kept = n_kept)
ggplot(kept_df, aes(date, n_kept)) +
  geom_line() +
  labs(title = "Number of Series Kept by the Lasso",
       x = "Forecast origin", y = "Series kept") +
  theme_minimal()
#The lasso does not keep the same number of series in every trianing sample, it ranges widely. This tells us that the lasso's choice of predictors is not stable. THis means the specific variables selected should not be read as the true drivers of unemployment.

#2.5
penalized_race <- function(target) {
  d <- fm |> mutate(y_next = lead(.data[[target]])) |> filter(!is.na(y_next))
  X <- d |> select(-date, -y_next) |> as.matrix()
  y <- d$y_next
  own <- X[, target]
  train <- d$date < as.Date("1979-12-01")
  val   <- d$date >= as.Date("1979-12-01") & d$date < as.Date("1989-12-01")
  lam <- c(ridge = 0, lasso = 1) |>            # choose lambda on the validation sample
    map_dbl(function(a) {
      f <- glmnet(X[train, ], y[train], alpha = a, lambda = grid)
      grid[which.min(colMeans((y[val] - predict(f, X[val, ]))^2))]
    })
  origins <- which(d$date >= as.Date("1989-12-01"))
  e_ar <- e_ridge <- e_lasso <- numeric(length(origins))
  for (j in seq_along(origins)) {
    T <- origins[j]
    tr <- 1:(T - 1)
    e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
    f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
    f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
    e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam["ridge"])
    e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam["lasso"])
  }
  tibble(target,
         RMSE_AR = sqrt(mean(e_ar^2)),
         RMSE_ridge = sqrt(mean(e_ridge^2)),
         RMSE_lasso = sqrt(mean(e_lasso^2)))
}

penalized_race("UNRATE")    # should match your results in 2.4
penalized_race("HOUST")

#The ridge has a higher RMSE (0.102) than the lasso (0.0761). Ridge works worse here because housing starts is a sparse problem, where only a few predictors likely matter. HOUST is the log level of housing starts and is very persistent over time - this months is very close to next months value (meaning one predictor, the current level, is the main predictor w a large coeff). Ridge fails because it shrinks every coefficient and spreads small weights across all series instead of zeroing them out. Lasso and AR(1) can zero out series and keep HOUST large. Meanwhile, UNRATE is a dense problem so ridge does better.

#3
elec <- vic_elec |>
  index_by(Date = as_date(Time)) |>
  summarise(Peak = max(Demand) / 1e3,          # peak half-hourly demand (GW)
            Temp = max(Temperature),           # daily max temperature (C)
            Holiday = any(Holiday)) |>
  mutate(Day = wday(Date, label = TRUE),       # day of the week
         Lag1 = lag(Peak, 1),                  # yesterday's peak
         Lag7 = lag(Peak, 7),                  # peak one week ago
         TempLag1 = lag(Temp, 1)) |>           # yesterday's max temperature
  filter(!is.na(Lag7)) |>
  as_tibble()

#3.1b

ggplot(elec, aes(Temp, Peak)) +
  geom_point(alpha = 0.4) +
  labs(title = "Daily Peak Electricity Demand vs. Max Temperature, Victoria",
       x = "Daily maximum temperature (°C)", y = "Peak demand (GW)") +
  theme_minimal()

#The relationship is a U curve, where electricity demand rises when temperatures are on the coldest and warmest ends of the spectrum. This is because cold weather requires heating and warmer requires cooling. Demand is steeper for hotter temps as air conditioning uses a drastic amount of power.





