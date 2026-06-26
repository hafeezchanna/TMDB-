# ==============================================
# IMDB Dataset Analysis and Visualization
# ==============================================

# Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import nltk
from nltk.corpus import stopwords
from collections import Counter
from pathlib import Path

# Download stopwords (only first time)
nltk.download('stopwords', quiet=True)

# ------------------------------------------
# Load Dataset
# ------------------------------------------

script_dir = Path(__file__).resolve().parent
data_file = script_dir / "IMDB Dataset.csv"

if not data_file.exists():
    raise FileNotFoundError(f"Dataset not found: {data_file}")

df = pd.read_csv(data_file)

# ------------------------------------------
# Basic Information
# ------------------------------------------

print("="*50)
print("First 5 Rows")
print(df.head())

print("\nDataset Shape")
print(df.shape)

print("\nColumns")
print(df.columns)

print("\nData Types")
print(df.dtypes)

print("\nMissing Values")
print(df.isnull().sum())

print("\nDuplicate Rows")
print(df.duplicated().sum())

# Remove duplicate rows
df = df.drop_duplicates()

# ------------------------------------------
# Sentiment Distribution
# ------------------------------------------

print("\nSentiment Count")
print(df['sentiment'].value_counts())

plt.figure(figsize=(6,5))
sns.countplot(data=df, x='sentiment')
plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.show()

# ------------------------------------------
# Review Length
# ------------------------------------------

df["Review_Length"] = df["review"].apply(len)

print(df["Review_Length"].describe())

plt.figure(figsize=(10,5))
sns.histplot(df["Review_Length"], bins=50, kde=True)
plt.title("Distribution of Review Length")
plt.xlabel("Characters")
plt.ylabel("Frequency")
plt.show()

# ------------------------------------------
# Boxplot
# ------------------------------------------

plt.figure(figsize=(8,5))
sns.boxplot(data=df, x="sentiment", y="Review_Length")
plt.title("Review Length by Sentiment")
plt.show()

# ------------------------------------------
# Average Review Length
# ------------------------------------------

avg_length = df.groupby("sentiment")["Review_Length"].mean()

plt.figure(figsize=(6,5))
avg_length.plot(kind='bar')
plt.title("Average Review Length")
plt.ylabel("Characters")
plt.show()

# ------------------------------------------
# Word Cloud (Positive Reviews)
# ------------------------------------------

positive_reviews = " ".join(df[df.sentiment=="positive"]["review"])

wordcloud = WordCloud(
    width=900,
    height=500,
    background_color="white"
).generate(positive_reviews)

plt.figure(figsize=(12,6))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title("Positive Reviews WordCloud")
plt.show()

# ------------------------------------------
# Word Cloud (Negative Reviews)
# ------------------------------------------

negative_reviews = " ".join(df[df.sentiment=="negative"]["review"])

wordcloud = WordCloud(
    width=900,
    height=500,
    background_color="black"
).generate(negative_reviews)

plt.figure(figsize=(12,6))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title("Negative Reviews WordCloud")
plt.show()

# ------------------------------------------
# Top 20 Most Frequent Words
# ------------------------------------------

stop_words = set(stopwords.words('english'))

text = " ".join(df["review"])

words = text.lower().split()

filtered_words = [
    word for word in words
    if word.isalpha() and word not in stop_words
]

word_freq = Counter(filtered_words)

top20 = word_freq.most_common(20)

word_df = pd.DataFrame(top20, columns=["Word","Frequency"])

plt.figure(figsize=(12,6))
sns.barplot(data=word_df, x="Frequency", y="Word")
plt.title("Top 20 Most Frequent Words")
plt.show()

# ------------------------------------------
# Pie Chart
# ------------------------------------------

sentiment_counts = df["sentiment"].value_counts()

plt.figure(figsize=(6,6))
plt.pie(
    sentiment_counts,
    labels=sentiment_counts.index,
    autopct="%1.1f%%",
    startangle=90
)
plt.title("Sentiment Percentage")
plt.show()

# ------------------------------------------
# Correlation (Numeric Columns)
# ------------------------------------------

numeric = df.select_dtypes(include='number')

if len(numeric.columns) > 0:
    plt.figure(figsize=(6,5))
    sns.heatmap(numeric.corr(), annot=True, cmap="Blues")
    plt.title("Correlation Heatmap")
    plt.show()

# ------------------------------------------
# Save Cleaned Dataset
# ------------------------------------------

df.to_csv("IMDB_Cleaned.csv", index=False)

print("\nCleaned dataset saved as IMDB_Cleaned.csv")

print("\nAnalysis Completed Successfully!")