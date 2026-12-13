#3.a
# compute euclidean distances
distdrinks <- dist(t(dranks), method = "euclidean",
                   diag = TRUE, upper = TRUE)

# hierarchical clustering method of Ward on squared Euclidean distance
hiclust_drinks <- hclust(distdrinks, "ward.D2")

# plot dendrogram
par(pty = "s")
plot(hiclust_drinks, hang = -1,
     main = "Ward clustering of soft drinks")

#3.b
# compute euclidean distances
distpersons <- dist(dranks, method = "euclidean",
                    diag = TRUE, upper = TRUE)

# Ward clustering
hiclust_persons <- hclust(distpersons, "ward.D2")

# 3-cluster solution
clustvar <- cutree(hiclust_persons, k = 3)
table(clustvar)

library(psych)

# centroid of 3-cluster solution Ward
nclust <- 3
stat <- describeBy(dranks, clustvar, mat=TRUE)
hcenter <- matrix(stat[,5], nrow=nclust)
rownames(hcenter) <- paste("c_",rep(1:nclust),sep="")
colnames(hcenter) <- c(colnames(dranks))
round(hcenter,2)

# Radar chart (code generated using GenAI)
library(fmsb)

radar_data <- as.data.frame(rbind(rep(10,10), rep(1,10), hcenter))

radarchart(radar_data, axistype=1, pcol=c("red","blue","green3"),
           plwd=2, plty=1)

legend("topright", legend=rownames(hcenter),
       col=c("red","blue","green3"), lty=1)

#3.c
library(smacof)

# Two-dimensional unconditional ordinal unfolding
m_drinks <- unfolding(delta = dranks, ndim = 2, type = "ordinal",
                      conditionality = "unconditional", ties = "primary",
                      itmax = 10000, lambda = 0.5, omega = 1)

m_drinks

# Cluster assignment for color-coding the configuration plot
my_colors <- c("red", "blue", "green3")[clustvar]

# Joint configuration plot
plot(m_drinks, plot.type = "conf", col.rows = my_colors,
     pch = 16, cex = 0.8, main = "Joint Configuration Plot")

legend("bottomright", legend = c("Cluster 1", "Cluster 2", "Cluster 3"),
       col = c("red", "blue", "green3"), pch = 16, bty = "n")
