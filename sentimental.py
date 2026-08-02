import time# caching ke liye vectorizer function define karo 
t=time.time()
import numpy as np
from sklearn.linear_model import LogisticRegression
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
import streamlit as st
from joblib import Parallel,delayed
import joblib
text=st.text_input("write your review below")
regr=joblib.load('logistic_regression_obj.pkl')
vectorizer=joblib.load('vectorizer.pkl')
tf=joblib.load('tfidf.pkl')
target=vectorizer.transform([text])
tf_target=tf.transform(target)
prediction=regr.predict(tf_target)
if prediction[0]==1:
      sentiment="positive review"
else:
     sentiment="negative review"

if st.button("submit"):
    if sentiment=="positive review":
       st.success(sentiment)
    else:
      st.success(sentiment)
    st.info(f"benchmark for execution time:{time.time()-t}")
     




    





