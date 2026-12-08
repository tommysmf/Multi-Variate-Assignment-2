# setwd("~/Documents/1.Uni/2026.27/2.MultiVariate/Assignment 2")
load("data.train.Rdata")    # data.train  : 3500 x 784 matrix
load("data.test.Rdata")     # data.test   : 1530 x 784 matrix
load("target.train.Rdata")  # target.train: 0 = normal, 1 = pneumonia
load("target.test.Rdata")   # target.test

dim(data.train); dim(data.test)
table(target.train); prop.table(table(target.train))
table(target.test);  prop.table(table(target.test))

#------------------------------------------------------------------------------
# a) Center data.train, PCA, select #PCs explaining 90% of variance, scores
#------------------------------------------------------------------------------
# center the variables 
ctrain <- scale(data.train, center = TRUE, scale = FALSE)

# PCA on the centered data (= eigen decomposition of the covariance matrix)
pca <- prcomp(ctrain, center = FALSE, scale. = FALSE)

# eigenvalues, proportion and cumulative proportion of explained variance
eigval  <- pca$sdev^2
propvar <- eigval / sum(eigval)
cumvar  <- cumsum(propvar)
round(cbind(eigenvalue = eigval, prop = propvar, cum = cumvar)[1:30, ], 4)

# number of components needed for 90% explained variance
ncomp <- which(cumvar >= 0.90)[1]
ncomp
cumvar[ncomp - 1]; cumvar[ncomp]

# scree plot / cumulative variance plot
par(mfrow = c(1, 2))
plot(eigval[1:50], type = "b", pch = 19, xlab = "Component", ylab = "Eigenvalue",
     main = "Scree plot (first 50 PCs)")
abline(v = ncomp, lty = 2, col = "red")
plot(cumvar[1:100], type = "l", lwd = 2, xlab = "Number of components",
     ylab = "Cumulative proportion of variance", main = "Cumulative explained variance")
abline(h = 0.90, v = ncomp, lty = 2, col = "red")
par(mfrow = c(1, 1))

# rotation matrix (loadings) of the selected components: 784 x ncomp
rot <- pca$rotation[, 1:ncomp]

# scores of the training observations on the selected components
train.pc <- ctrain %*% rot          # identical to pca$x[, 1:ncomp]
all.equal(unname(train.pc), unname(pca$x[, 1:ncomp]))
dim(train.pc)
round(head(train.pc[, 1:5]), 3)

# check: scores are centered, uncorrelated, variances = eigenvalues
round(colMeans(train.pc)[1:5], 10)
round(apply(train.pc, 2, var)[1:5], 2); round(eigval[1:5], 2)

# visual: first two PCs coloured by class
plot(train.pc[, 1], train.pc[, 2], col = ifelse(target.train == 1, "red", "blue"),
     pch = 20, cex = 0.5, xlab = "PC1", ylab = "PC2",
     main = "Training set: scores on PC1 and PC2")
legend("topright", c("normal (0)", "pneumonia (1)"), col = c("blue", "red"), pch = 20)

# visual: mean image and first 4 eigen-images (loadings reshaped to 28 x 28)
show.img <- function(v, main = "") {
  image(t(matrix(v, 28, 28))[, 28:1], col = gray.colors(256),
        axes = FALSE, main = main)
}
par(mfrow = c(1, 5), mar = c(1, 1, 2, 1))
show.img(colMeans(data.train), "mean image")
for (j in 1:4) show.img(rot[, j], paste0("PC", j))
par(mfrow = c(1, 1), mar = c(5, 4, 4, 2) + 0.1)

#------------------------------------------------------------------------------
# b) Center data.test and project it on the rotation matrix of the training set
#------------------------------------------------------------------------------
# center the test variables (as asked: with the column means of data.test)
ctest <- scale(data.test, center = TRUE, scale = FALSE)
# Alternative (no use of test information at all): center with training means
# ctest <- scale(data.test, center = colMeans(data.train), scale = FALSE)

# test scores on the selected components, using the TRAINING rotation matrix
test.pc <- ctest %*% rot
dim(test.pc)
round(head(test.pc[, 1:5]), 3)

# proportion of the test-set variance captured by these ncomp training components
sum(apply(test.pc, 2, var)) / sum(apply(ctest, 2, var))

# test scores are no longer exactly uncorrelated (rotation is not optimal for test)
round(cor(test.pc[, 1:5]), 3)

#save data for parts c and d
save(ctrain, ctest, train.pc, test.pc, target.train, target.test, ncomp,
     file = "ab.RData")
