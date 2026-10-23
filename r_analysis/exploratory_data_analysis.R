install.packages("readr")
library(readr)

sheet1 <- read_csv("../sheet1_cleaned.csv")
sheets2and3 <- read_csv("../sheets2and3_cleaned.csv")

spec(sheet1)
head(sheet1)

spec(sheets2and3)
head(sheets2and3)
