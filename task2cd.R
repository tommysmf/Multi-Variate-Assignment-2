# load results of part a and b (created by the a/b script, see save() line there)
load("ab.RData")

library(MASS)
library(class)
library(HDclassif)
library(randomForest)
library(xgboost)

# helper function for hit sens and spec
perf <- function(y, pred) {
  c(hit  = mean(pred == y),
    sens = mean(pred[y == 1] == 1),
    spec = mean(pred[y == 0] == 0))
}

# helper function: classify with cut-off 1/2 (Bayes) and 1/6 (cost 5:1),
# return hit/sens/spec for train and test as 4 table rows
evaluate <- function(model, prob_train, prob_test) {
  rbind(
    data.frame(model, scenario = "Bayes", set = "train", t(perf(target.train, prob_train > 1/2))),
    data.frame(model, scenario = "Bayes", set = "test",  t(perf(target.test,  prob_test > 1/2))),
    data.frame(model, scenario = "Cost5", set = "train", t(perf(target.train, prob_train > 1/6))),
    data.frame(model, scenario = "Cost5", set = "test",  t(perf(target.test,  prob_test > 1/6)))
  )
}

# empty results table, filled up model by model
results <- data.frame()

# put PC scores and class label in one data frame
train_df <- data.frame(train.pc, y = factor(target.train))
test_df  <- data.frame(test.pc)

# LDA
lda_fit    <- lda(y ~ ., data = train_df)
pred_train <- predict(lda_fit, train_df)
pred_test  <- predict(lda_fit, test_df)

# add train/test performance for both scenarios to the results table
results <- rbind(results, evaluate("LDA", pred_train$posterior[, 2], pred_test$posterior[, 2]))


#QDA
qda_fit <- qda(y ~ ., data = train_df)
pred_train <- predict(qda_fit, train_df)
pred_test <- predict(qda_fit, test_df)

results <- rbind(results, evaluate("QDA", pred_train$posterior[, 2], pred_test$posterior[, 2]))


#KNN

set.seed(1)

errors_k <- numeric(30)
costs_k <-  numeric(30)

for (k in 1:30) {
  pred_cv <- as.numeric(as.character(knn.cv(train.pc, factor(target.train), k = k)))
  FN <- sum(pred_cv == 0 & target.train == 1)
  FP <- sum(pred_cv == 1 & target.train == 0)
  errors_k[k] <- FN + FP
  costs_k[k] <- 5*FN + FP
}

k_minerror <- which.min(errors_k)
k_mincost <- which.min(costs_k)

k_minerror
k_mincost


pred_bayes_train <- as.numeric(as.character(knn(train.pc, train.pc, target.train, k = k_minerror)))
pred_bayes_test  <- as.numeric(as.character(knn(train.pc, test.pc,  target.train, k = k_minerror)))

pred_cost_train  <- as.numeric(as.character(knn(train.pc, train.pc, target.train, k = k_mincost)))
pred_cost_test   <- as.numeric(as.character(knn(train.pc, test.pc,  target.train, k = k_mincost)))

# add KNN train/test performance for both scenarios to the results table
results <- rbind(results,
                 data.frame(model = "KNN", scenario = "Bayes", set = "train", t(perf(target.train, pred_bayes_train))),
                 data.frame(model = "KNN", scenario = "Bayes", set = "test",  t(perf(target.test,  pred_bayes_test))),
                 data.frame(model = "KNN", scenario = "Cost5", set = "train", t(perf(target.train, pred_cost_train))),
                 data.frame(model = "KNN", scenario = "Cost5", set = "test",  t(perf(target.test,  pred_cost_test)))
)


#HDDA

HDDA_fit <- hdda(ctrain, target.train,"AKJBKQKD", com_dim = 30)

pred_train <- predict(HDDA_fit, ctrain)
pred_test <- predict(HDDA_fit, ctest)

results <- rbind(results, evaluate("HDDA", pred_train$posterior[, 2], pred_test$posterior[, 2]))

#RF

rf_fit <- randomForest(x = ctrain, y = factor(target.train), mtry = 28, ntree = 500)

#plot to see if ntree 500 is reasonable
plot(rf_fit, main = "Random forest: OOB error vs number of trees")
legend("topright", legend = c("OOB (overall)", "class 0 (normal)", "class 1 (pneumonia)"),
       col = 1:3, lty = 1:3)

pred_train <- predict(rf_fit, ctrain, type = "prob")[ , 2]
pred_test <- predict(rf_fit, ctest, type = "prob")[, 2]

results <- rbind(results, evaluate("RF", pred_train, pred_test))


#Gradient Boosting
#xgb.Dmatrix
dtrain <- xgb.DMatrix(ctrain,label = target.train)
dtest <- xgb.DMatrix(ctest,label = target.test)

# XGBoost parameters (values from the course slides example; colsample_bytree ~ 4/13)
params <- list(
  objective        = "binary:logistic",  
  eval_metric      = "logloss",          
  eta              = 0.05,               
  max_depth        = 4,                  
  subsample        = 0.8,                
  colsample_bytree = 0.3                 
)

#xgboost 5 fold CV
set.seed(1)

cv <- xgb.cv(
  params = params,
  data = dtrain,
  nrounds = 500,               
  nfold = 5,                    
  early_stopping_rounds = 20,   
  verbose = 0)

best_nrounds <- cv$early_stop$best_iteration
best_nrounds

final_xgfit <- xgb.train(params = params,
                         data = dtrain,
                         nrounds = best_nrounds)
pred_train <- predict(final_xgfit, dtrain)
pred_test <- predict(final_xgfit, dtest)

results <- rbind(results, evaluate("XG BOOST", pred_train, pred_test))
results

save(results, file = "results.RData")
