library(readr)

sheet1 <- read_csv("../data/sheet1.csv")
sheets2and3 <- read_csv("../data/sheets2and3.csv")

spec(sheet1)
head(sheet1)

spec(sheets2and3)
head(sheets2and3)