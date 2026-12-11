
load("results.RData")      

results              
nrow(results)   #should be 4*6 = 24           

results[, c("hit", "sens", "spec")] <- round(results[, c("hit", "sens", "spec")], 3)


# overview table, train and test side by side
train <- results[results$set == "train", ]
test  <- results[results$set == "test",  ]

overview <- data.frame(
  model      = train$model,
  scenario   = train$scenario,
  hit_train  = train$hit,  hit_test  = test$hit,
  sens_train = train$sens, sens_test = test$sens,
  spec_train = train$spec, spec_test = test$spec
)
overview

#plotting: AI written code
# plot of hit rate, sensitivity and specificity per model
library(ggplot2)

# make sure the boosting label is short
results$model[results$model == "XG BOOST"] <- "XGB"

# ggplot wants one value per row, so stack hit/sens/spec under each other
long <- reshape(results, direction = "long",
                varying = c("hit", "sens", "spec"),
                v.names = "value",
                timevar = "measure",
                times = c("hit", "sens", "spec"))

# put the models (reversed, so LDA is at the top) and the sets in a logical order
long$model <- factor(long$model, levels = rev(c("LDA", "QDA", "KNN", "HDDA", "RF", "XGB")))
long$set   <- factor(long$set, levels = c("train", "test"))

# nicer names for the panels
long$measure  <- factor(long$measure, levels = c("hit", "sens", "spec"),
                        labels = c("Hit rate", "Sensitivity", "Specificity"))
long$scenario <- factor(long$scenario, levels = c("Bayes", "Cost5"),
                        labels = c("Bayes (equal costs)", "Cost: FN = 5 x FP"))

# dot plot: train vs test per model, connected by a line (length of the line = overfitting)
p <- ggplot(long, aes(x = value, y = model)) +
  geom_line(aes(group = model), colour = "grey60") +
  geom_point(aes(shape = set, colour = set), size = 2.5) +
  facet_grid(scenario ~ measure) +
  scale_x_continuous(limits = c(0.2, 1), breaks = seq(0.2, 1, 0.2)) +
  scale_shape_manual(values = c(train = 1, test = 16)) +       # open circle = train, filled = test
  scale_colour_manual(values = c(train = "grey40", test = "black")) +
  labs(x = "Value", y = NULL, shape = "Data set", colour = "Data set") +
  theme_bw() +
  theme(panel.grid.minor = element_blank(),
        strip.background = element_rect(fill = "grey92"),
        legend.position = "bottom")
p

# save plot
ggsave("plot_results_task2.png", plot = p, width = 9, height = 5, dpi = 300)
