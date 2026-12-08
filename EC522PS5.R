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

#3.2

features <- c("Day", "Holiday", "Temp", "Lag1", "Lag7")

fit_xgb <- function(d, depth, eta, rounds) {
  xgboost(x = d[features], y = d$Peak, nrounds = rounds, max_depth = depth,
          learning_rate = eta, nthreads = 1, seed = 422)
}

tr <- filter(elec, year(Date) == 2012)
va <- filter(elec, year(Date) == 2013)

xgb_grid <- expand_grid(depth = c(2, 4, 6), eta = c(0.05, 0.3), rounds = c(100, 500))
xgb_grid$val_rmse <- NA
for (i in 1:nrow(xgb_grid)) {
  m <- fit_xgb(tr, xgb_grid$depth[i], xgb_grid$eta[i], xgb_grid$rounds[i])
  xgb_grid$val_rmse[i] <- sqrt(mean((va$Peak - predict(m, va[features]))^2))
}
xgb_grid <- arrange(xgb_grid, val_rmse)
xgb_grid
best <- xgb_grid[1, ]

#12 combinations are tried. The top combo is chosen (lowest RMSE of 0.315) - depth 2, learning rate 0.3, 100 rounds. Deeper trees tend to do worse than shallow ones here. This suggest deeper trees could be overfitting.

#3.3

test_dates <- elec$Date[year(elec$Date) == 2014]
refit_dates <- test_dates[seq(1, length(test_dates), by = 28)]

elec_fc <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_lin  <- lm(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train)
  m_quad <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + Lag1 + Lag7, data = train)
  m_rf   <- ranger(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train, seed = 422)
  m_xgb  <- fit_xgb(train, best$depth, best$eta, best$rounds)
  elec_fc <- bind_rows(elec_fc, tibble(
    Date = test$Date, Actual = test$Peak,
    srw = test$Lag7,
    linear = predict(m_lin, test),
    quadratic = predict(m_quad, test),
    forest = predict(m_rf, test)$predictions,
    boosting = predict(m_xgb, test[features])))
}

elec_accuracy <- function(fc) {
  fc |>
    pivot_longer(-c(Date, Actual), names_to = "Model", values_to = "Forecast") |>
    group_by(Model) |>
    summarise(RMSE = sqrt(mean((Actual - Forecast)^2)),
              MAE = mean(abs(Actual - Forecast))) |>
    arrange(RMSE)
}
elec_accuracy(elec_fc)

#3.3a
saveRDS(elec_fc, "results/elec_fc.rds")
#The models rank (from best to worst) as boosting, quadratic, forest, linear, then srw. In class for total daily demand the rankings were Temp2, boost, forest, linear, srw. Only the top two changed with boosting now beating quadratic. This could potentially be because peak demand depends on the spikes on the hottest days, which may create an even more nonlinear relationship. It is important to note that the wins were never that large. With daily quadratic's RMSE was 7.905 and boosting was 8.070, whereas with peak quadratic's RMSE was 0.337 and boosting's was .318.
#3.3b
max(elec$Peak[year(elec$Date) <= 2013])
elec_fc |> filter(Actual > max(elec$Peak[year(elec$Date) <= 2013]))
#The days higher than 8.897406 (peak in 2012-2013) were 2014-01-14, 2014-01-15,2014-01-16,2014-01-17, and 2014-01-28. 
#FOr these days, the forecasts of forest and boosting were much lower that the quadratic regression (for ex, on 01-14 forest was 7.67, boosting was 8.68, quadratic was 9.72). Quadratic over forecasted while trees under forecasted. The reasion that the trees couldnt forecast these spikes (and under forecasted) is because a tree's forecast is the average of the values in the leaves so the forecast cannot be above or below any of the preexisting values. This matters to a grid operater because they need to constantly balance the power grids and missing a peak could cause blackouts. Underforecasting can cause blackouts while overforescting only costs money.
#add graph
#3.4
features2 <- c(features, "TempLag1")       # add yesterday's temperature

elec_fc2 <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_quad2 <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + TempLag1 + I(TempLag1^2) +
                  Lag1 + Lag7, data = train)
  m_xgb2 <- xgboost(x = train[features2], y = train$Peak, nrounds = best$rounds,
                    max_depth = best$depth, learning_rate = best$eta,
                    nthreads = 1, seed = 422)
  elec_fc2 <- bind_rows(elec_fc2, tibble(
    Date = test$Date, Actual = test$Peak,
    quadratic_templag = predict(m_quad2, test),
    boosting_templag = predict(m_xgb2, test[features2])))
}
elec_accuracy(elec_fc2)
elec_accuracy(left_join(elec_fc, select(elec_fc2, -Actual), by = "Date"))
#The best model overall now is the quadratic. THe new feature lowered the quadratic RMSE from 0.337 to 0.272, and it lowered the boosting RMSE from 0.318 to 0.300. This tells us that choosing a fancier model is not as important as building better features. Switching from quadratic to booting in 3.3 only reduced RMSE by 0.019, while adding lag of temp to the quadratic reduced RMSE by 0.065.
#4
ids <- c("USREC", "GS10", "TB3MS", "UNRATE")
rec_raw <- map(ids, \(id) fredr(series_id = id) |>
                 select(date, value) |>
                 rename(!!id := value)) |>
  reduce(inner_join, by = "date")
write_csv(rec_raw, "data/recession_data.csv")

rec_raw <- read_csv("data/recession_data.csv", show_col_types = FALSE)

#4.2
rec_race <- function(h) {
  d <- rec_raw |>
    mutate(term = GS10 - TB3MS,                    # term spread
           dunemp = UNRATE - lag(UNRATE, 3),       # 3-month change in unemployment
           rec_h = lead(USREC, h)) |>              # recession h months later
    filter(date >= as.Date("1954-01-01"),
           date <= as.Date("2024-12-01") - months(h))
  first <- which(d$date == as.Date("1979-12-01"))
  out <- NULL
  for (o in first:nrow(d)) {
    train <- d[1:(o - h), ]                        # outcomes known by month o
    m_term <- glm(rec_h ~ term, family = binomial, data = train)
    m_unemp <- glm(rec_h ~ dunemp, family = binomial, data = train)
    m_both <- glm(rec_h ~ term + dunemp, family = binomial, data = train)
    m_rf <- ranger(factor(rec_h) ~ term + dunemp, data = train,
                   probability = TRUE, num.trees = 500)
    out <- bind_rows(out, tibble(
      origin = d$date[o],
      target = d$date[o] + months(h),
      y = d$rec_h[o],
      bench = mean(train$rec_h),
      logit_term = predict(m_term, d[o, ], type = "response"),
      logit_unemp = predict(m_unemp, d[o, ], type = "response"),
      logit_both = predict(m_both, d[o, ], type = "response"),
      forest = predict(m_rf, d[o, ])$predictions[, "1"]))
  }
  out
}

set.seed(422)
rec_fc_3 <- rec_race(3)
set.seed(422)
rec_fc_12 <- rec_race(12)
saveRDS(rec_fc_3, "results/rec_fc_3.rds")
saveRDS(rec_fc_12, "results/rec_fc_12.rds")
#4.3
score <- function(fc) {
  fc |>
    pivot_longer(bench:forest, names_to = "Model", values_to = "p") |>
    group_by(Model) |>
    summarise(Brier = mean((y - p)^2),
              AUC = as.numeric(auc(y, p, quiet = TRUE)))
}
score(rec_fc_3)
score(rec_fc_12)

#4.3a
rec_fc_3 <- readRDS("results/rec_fc_3.rds")
rec_fc_12 <- readRDS("results/rec_fc_12.rds")
score(rec_fc_3) |> knitr::kable(digits = 3)
score(rec_fc_12) |> knitr::kable(digits = 3)
#At h=3 the best predictor is logit_unemp wins with a lowest brier and highest AUC. At h=12, logit_term wins with the lowest brier and highest AUC. Neither beats the benchmark at both horizons. The best predictor changes with the horizon because term spread and monetary policy takes a while to work (why term is best at h=12), while unemp moves right before a recession starts (why its best at h=3).

#4.3b
sum(rec_fc_3$y)
sum(diff(rec_fc_3$y) == 1)
#The random forest forecasts bettter than term but worse than unemp for h=3, and about the same as unemp and worse than term for h=12. The forest beats the model with the wrong predictor for that horizon but loses to the rigt predictor model. A flexible machine learning model might oevrfit here because with only 5 recessions in the data it is hard to establish true relationships and trends.
#4.4a
rec_fc_3 |>
  ggplot(aes(target)) +
  geom_area(aes(y = y), fill = "grey85") +
  geom_line(aes(y = logit_unemp), color = "#D55E00") +
  labs(title = "Probability of Recession in Three Months, Logit with Unemployment Change",
       x = "Month being forecast", y = "Probability") +
  theme_minimal()
#The forecasts only really rise once a recession is already underway. This could affect a policymaker because they cannot proactively make policies and will have to wait till a recession is already beginning to remedy with policy. This is easy to see in 2008 where the peak forecast wasnt reached until the recession was almost over.
#4.4b
roc_3 <- roc(rec_fc_3$y, rec_fc_3$logit_unemp, quiet = TRUE)
plot(roc_3, legacy.axes = TRUE)

rec_fc_3 |>
  mutate(bin = cut(logit_unemp, c(0, 0.1, 0.2, 0.4, 1))) |>
  group_by(bin) |>
  summarise(months = n(),
            avg_forecast = mean(logit_unemp),
            share_recession = mean(y))
#The model is not well calibrated overrall. In 0,0.1 it overforecast at 6.92% when the actual was only 0.392%. In the 0.1,0.2 bin it forecast about right at 13.4% where the actual was 11.8%. FOr 0.2,0.4, it was too low at 27.8% when the actual was 44.7%. For 0.4,1 it over forecat again at 60.9% with the actual being 41.7%.
#4.4c
rec_fc_3 |>
  summarise(TPR = mean(logit_unemp[y == 1] > 0.25),
            FPR = mean(logit_unemp[y == 0] > 0.25))
#The true positive rate for this rule in 49.1% and the FPR id 5.82%. This means the manufacturer will correctly cut back production 49.1% of the time, and cut it back when it shouldnt be 5.82% of the time. If a missed recession costs more than a false alarm, this rule should be lowered (cut back at a lower threshold) as you are only capturing about half of the recessions, and according to our curve you can add true positives without adding a lot of false positives. 
saveRDS(list(e_ar = e_ar, e_ridge = e_ridge, e_lasso = e_lasso, n_kept = n_kept), "results/unrate_tscv.rds")
saveRDS(unrate_results, "results/unrate_results.rds")
penalized <- bind_rows(penalized_race("UNRATE"), penalized_race("HOUST"))
saveRDS(penalized, "results/penalized.rds")
saveRDS(elec_fc2, "results/elec_fc2.rds")

