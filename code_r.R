#part 1
sink("code_output.txt")
# Load Required Libraries
if (!require(cluster)) install.packages("cluster", dependencies = TRUE)
if (!require(e1071)) install.packages("e1071", dependencies = TRUE)
if (!require(rpart)) install.packages("rpart", dependencies = TRUE)
if (!require(caret)) install.packages("caret", dependencies = TRUE)
if (!require(class)) install.packages("class", dependencies = TRUE)
if (!require(car)) install.packages("car", dependencies = TRUE)

library(cluster)
library(e1071)
library(rpart)
library(caret)
library(class)
library(car)

# Read Dataset
data <- read.csv("C:/Users/leena/Downloads/diabetes_unclean.csv")
head(data)
str(data)
dim(data)
summary(data)

# Handling Missing Values
any(is.na(data))
colSums(is.na(data))
dataClean <- na.omit(data)
any(is.na(dataClean))
dim(dataClean)

# Clean Categorical Columns
dataClean$Gender <- factor(tolower(trimws(dataClean$Gender)))
dataClean$CLASS  <- factor(toupper(trimws(dataClean$CLASS)))

# Remove irrelevant columns
dataClean <- dataClean[, !(names(dataClean) %in% c("ID", "No_Pation"))]

# Descriptive Statistics
numeric_clean <- dataClean[, sapply(dataClean, is.numeric)]
stats <- data.frame(
  Min = apply(numeric_clean, 2, min),
  Max = apply(numeric_clean, 2, max),
  Mean = apply(numeric_clean, 2, mean),
  SD = apply(numeric_clean, 2, sd),
  Q1 = apply(numeric_clean, 2, quantile, 0.25),
  Q3 = apply(numeric_clean, 2, quantile, 0.75)
)
print(stats)

# Visualization Section
pdf("Full Visuals Report.pdf")

# Pie Chart for CLASS distribution
class_counts <- table(dataClean$CLASS)
pie(class_counts, labels = paste(names(class_counts), round(100 * prop.table(class_counts), 1), "%"),
    main = "CLASS Distribution", col = c("skyblue", "orange", "salmon"))

# Histograms
for (col in names(numeric_clean)) {
  hist(numeric_clean[[col]], main = paste("Histogram of", col),
       xlab = col, col = "skyblue", border = "white")
}

# Boxplots
for (col in names(numeric_clean)) {
  boxplot(numeric_clean[[col]], main = paste("Boxplot of", col),
          col = "lightblue", ylab = col)
}

# Correlation Heatmap
cor_matrix <- cor(numeric_clean)
heatmap(cor_matrix, main = "Correlation Matrix",
        col = colorRampPalette(c("white", "blue"))(100))

# Scatterplot Matrix
scatterplotMatrix(dataClean[, c("AGE", "HbA1c", "Chol", "TG", "LDL", "BMI")],
                  main = "Scatterplot Matrix")

#part 2

# K-means Clustering
x <- numeric_clean
model_k3 <- kmeans(x, centers = 3)
clusplot(x, model_k3$cluster, main = "K-means (k=3)", color = TRUE, shade = TRUE, labels = 2, lines = 0)

clusplot(x, kmeans(x, 2)$cluster, main = "K-means (k=2)", color = TRUE, shade = TRUE, labels = 2, lines = 0)
clusplot(x, kmeans(x, 4)$cluster, main = "K-means (k=4)", color = TRUE, shade = TRUE, labels = 2, lines = 0)
clusplot(x, kmeans(x, 5)$cluster, main = "K-means (k=5)", color = TRUE, shade = TRUE, labels = 2, lines = 0)

# Splitting the Data
set.seed(123)
trainIndex <- createDataPartition(dataClean$CLASS, p = 0.7, list = FALSE)
train <- dataClean[trainIndex, ]
test  <- dataClean[-trainIndex, ]

# Convert Gender to numeric for KNN
train$Gender <- as.numeric(train$Gender)
test$Gender <- as.numeric(test$Gender)

#part3

# Machine Learning Models

# Naive Bayes
nb_model <- naiveBayes(CLASS ~ ., data = train)
nb_pred <- predict(nb_model, test)
nb_conf <- confusionMatrix(nb_pred, test$CLASS)

# Decision Tree
tree_model <- rpart(CLASS ~ ., data = train, method = "class")
tree_pred <- predict(tree_model, test, type = "class")
tree_conf <- confusionMatrix(tree_pred, test$CLASS)

# KNN
knn_pred <- knn(train = train[, -ncol(train)], test = test[, -ncol(test)], cl = train$CLASS, k = 5)
knn_conf <- confusionMatrix(knn_pred, test$CLASS)

# SVM
svm_model <- svm(CLASS ~ ., data = train)
svm_pred <- predict(svm_model, test)
svm_conf <- confusionMatrix(svm_pred, test$CLASS)

# Helper function to get the average of a metric across all valid classes
get_avg_metric <- function(conf_matrix, metric) {
  valid_classes <- which(!is.na(conf_matrix$byClass[, metric]))
  mean(conf_matrix$byClass[valid_classes, metric])
}

# Function to calculate the F1-Score using precision and recall
get_f1 <- function(precision, recall) {
  if (precision + recall == 0) return(0)
  return(2 * precision * recall / (precision + recall))
}

# Create comparison table for all models
results <- data.frame(
  Algorithm = c("Naive Bayes", "Decision Tree", "KNN", "SVM"),
  Accuracy = c(
    nb_conf$overall['Accuracy'],
    tree_conf$overall['Accuracy'],
    knn_conf$overall['Accuracy'],
    svm_conf$overall['Accuracy']
  )
)

# Calculate classification error (1 - accuracy)
results$Classification_Error <- 1 - results$Accuracy

# Get average precision and recall for each model
results$Precision <- c(
  get_avg_metric(nb_conf, 'Pos Pred Value'),
  get_avg_metric(tree_conf, 'Pos Pred Value'),
  get_avg_metric(knn_conf, 'Pos Pred Value'),
  get_avg_metric(svm_conf, 'Pos Pred Value')
)

results$Recall <- c(
  get_avg_metric(nb_conf, 'Sensitivity'),
  get_avg_metric(tree_conf, 'Sensitivity'),
  get_avg_metric(knn_conf, 'Sensitivity'),
  get_avg_metric(svm_conf, 'Sensitivity')
)

# Calculate F1-Score based on precision and recall
results$F1_Measure <- mapply(get_f1, results$Precision, results$Recall)

# Print the final comparison table
print(results)
# Stop logging output
sink()

# Close PDF
dev.off()