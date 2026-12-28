import streamlit as st
import pandas as pd
import numpy as np
import joblib


# Page Configuration
st.set_page_config(page_title="Audible Insights",
                   page_icon="📚",
                   layout="wide")

@st.cache_resource
def load_model():
    return joblib.load("recommender.joblib")

@st.cache_data
def load_data():
    df=pd.read_csv("Audible_Clustered_Dataset.csv")
    df["Genres"] = df["Genres"].fillna("")
    return df

model=load_model()
books = model["books"]
df = load_data()

COLUMNS=["Book Name", "Author", "Rating", "Number of Reviews", "Price"]

def weighted_rating(data):
    c=df['Rating'].mean()
    m=df['Number of Reviews'].median()
    v=data['Number of Reviews']
    return (v* data['Rating']+ m*c)/(v+m)

def show(table):
    st.dataframe(table[COLUMNS],hide_index=True,width='stretch')

st.title("📚 Audible Insights: Book Recommendations")
page=st.sidebar.radio("GO TO",["Recommend by book", "Recommend by genre", "Hidden gems", "EDA"])


if page=="Recommend by book":
    labels=books['Book Name']+"|"+books['Author']
    i=st.selectbox("Pick a book you like", books.index, index=None,
                     format_func=lambda x: labels[x], placeholder="Type a book name")
    method = st.radio("Model", ["Hybrid", "Content-based", "Cluster-based"], horizontal=True)
    n = st.slider("How many books?",3,15,5)

    if i is not None:
        key = {"Hybrid": "hybrid", "Content-based": "content", "Cluster-based": "cluster"}[method]
        scores=model[key][i].copy()
        scores[i]=-np.inf
        top = np.argsort(-scores)[:n]
        st.subheader("You may also like")
        show(books.iloc[top])

elif page == "Recommend by genre":
    genre_list=sorted(set(df["Genres"].str.split("|").explode()) - {""})
    chosen = st.multiselect("Pick your favourite genres", genre_list)
    n = st.slider("How many books?",3,15,5)

    if chosen:
        found=df[df["Genres"].apply(lambda g: any(c in g.split("|") for c in chosen))]
        top=found.assign(Score=weighted_rating(found)).nlargest(n, "Score")
        show(top)

elif page == "Hidden gems":
    st.write("Highly rated books that few people have reviewed.")
    min_rating =st.slider("Minimum rating",4.0,5.0,4.7,0.1)
    median = df["Number of Reviews"].median()
    gems = df[(df["Rating"] >= min_rating) & df["Number of Reviews"].between(20, median)]
    show(gems.sort_values(["Rating", "Number of Reviews"], ascending=False).head(20))

else:
    c1,c2,c3=st.columns(3)
    c1.metric("Books",f"{len(df):,}")
    c2.metric("Authors",f"{df['Author'].nunique():,}")
    c3.metric("Average rating",f"{df['Rating'].mean():.2f}")

    left, right = st.columns(2)
    with left:
        st.subheader("Top 10 genres")
        genres = df["Genres"].str.split("|").explode()
        st.bar_chart(genres[genres != ""].value_counts().head(10), horizontal=True)
    with right:
        st.subheader("Rating distribution")
        st.bar_chart(df["Rating"].round(1).value_counts().sort_index())

    st.subheader("Most reviewed books")
    show(df.nlargest(10, "Number of Reviews"))
