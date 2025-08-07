import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
from sklearn.metrics import roc_auc_score,roc_curve
from sklearn.ensemble import VotingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

def FakeTrueNewsCaseStudy(datapath1,datapath2):
    
    Fake_df = pd.read_csv(datapath1)
    True_df = pd.read_csv(datapath2)
    
    Fake_df['label'] = 0
    True_df['label'] = 1
    
    df = pd.concat([Fake_df,True_df],ignore_index=True)
    
    print("Data loaded Successfully :")
    
    print(df.head())
    print(df.shape)
    
    print("Null Values in Data:\n", df.isnull().sum())
    
    df.dropna(subset=['title', 'text'], inplace=True)
    print(df.shape)
    
    df['content'] = df['title']+" "+ df['text']
    print(df.head())
    
    vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
    x = vectorizer.fit_transform(df['content'])
    y = df['label']
    
    x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.5, random_state=42,stratify=y)
    
    log_clf = LogisticRegression()
    dt_clf = DecisionTreeClassifier(max_depth=8)
    
    print("LogisticRegression Result  :")
    
    log_clf.fit(x_train,y_train)
    
    L_pred = log_clf.predict(x_test)
    
    print("LogisticRegression Accuracy is :",accuracy_score(y_test,L_pred)*100)
    
    cm = confusion_matrix(y_test,L_pred)
    print("LogisticRegression Confusion Matrix :",cm)
    
    print("DecisionTree Classifier Result :")
    
    dt_clf.fit(x_train,y_train)
    
    D_pred = dt_clf.predict(x_test)
    
    print("DecisionTree Classifier Accuracy is :",accuracy_score(y_test,D_pred)*100)
    
    cm = confusion_matrix(y_test,D_pred)
    print("DecisionTree Classifier Confusion Matrix :",cm)
    
    voting_hlf = VotingClassifier(
        estimators=[
            ('lr',log_clf),
            ('dt',dt_clf),
            ],
        voting='hard'
    )
    voting_hlf.fit(x_train,y_train)
    y_pred = voting_hlf.predict(x_test)
    
    print("Hard Voting Accuracy :",accuracy_score(y_test,y_pred)*100)
    
    cm = confusion_matrix(y_test,y_pred)
    print("Hard Voting Confusion Matrix :",cm)
    
    voting_clf = VotingClassifier(
        estimators=[
            ('lr',log_clf),
            ('dt',dt_clf),
            ],
        voting='soft'
    )
    voting_clf.fit(x_train,y_train)
    
    y_pred = voting_clf.predict(x_test)
    
    print("Soft Voting Accuracy :",accuracy_score(y_test,y_pred)*100)
    
    cm = confusion_matrix(y_test,y_pred)
    print("Soft Voting Confusion Matrix :",cm)  
    
def main():
    FakeTrueNewsCaseStudy("Fake.csv","True.csv")

if __name__ == "__main__":
    main()

