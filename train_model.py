import pandas as pd
import re
import nltk
import re
import pickle

nltk.download('stopwords')
from nltk.corpus import stopwords
stop=set(stopwords.words('english'))

def clean_text(text):
    text=str(text).lower()
    text=re.sub(r'[^a-z\s]','',text)
    words=[w for w in text.split() if w not in stop]
    return " ".join(words)

fake=pd.read_csv("data/Fake.csv")
true=pd.read_csv("data/True.csv")

fake['label']=0
true['label']=1
df=pd.concat([fake,true]).sample(frac=1,random_state=42).reset_index(drop=True)
df['cleaned_text']=df['text'].apply(clean_text)

from sklearn.feature_extraction.text import TfidfVectorizer
vectorizer=TfidfVectorizer(max_features=5000,ngram_range=(1,2))
X=vectorizer.fit_transform(df['cleaned_text'])
y=df['label']

from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

from sklearn.naive_bayes import MultinomialNB
model=MultinomialNB()
model.fit(X_train,y_train)
y_pred=model.predict(X_test)

from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:", classification_report(y_test, y_pred))
print("Confusion Matrix:", confusion_matrix(y_test, y_pred))

pickle.dump(model,open("models/model.pkl", "wb"))
pickle.dump(vectorizer, open("models/vectorizer.pkl", "wb"))

print("✅ Model and vectorizer saved successfully!")


