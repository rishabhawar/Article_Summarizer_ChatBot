import os
import streamlit as st
import pickle
import time
from langchain_openai import OpenAI
from langchain.chains import RetrievalQAWithSourcesChain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
from openai import embeddings

load_dotenv()

st.title("Article Research Tool")
st.sidebar.title("Article URLs")

urls = []
for i in range(3):
    url = st.sidebar.text_input(f"URL {i+1}")
    urls.append(url)

process_url_clicked = st.sidebar.button("Process URL")
file_path = "faiss_store_openai_vector"

main_placefolder = st.empty()
llm = OpenAI(temperature=0.8, max_tokens=500)

if process_url_clicked:
    pass

    #loading data
    loader = UnstructuredURLLoader(urls=urls)
    main_placefolder.text("Data Loading Started...")
    data = loader.load()

    #splitting data
    text_splitter = RecursiveCharacterTextSplitter(
        separators=['\n\n', '\n', '.', ','],
        chunk_size=1000
    )
    main_placefolder.text("Text Splitter Started...")
    docs = text_splitter.split_documents(data)

    #creating embeddings and saving it to FAISS index
    embeddings = OpenAIEmbeddings()
    vectorstore_openai = FAISS.from_documents(docs, embeddings)
    main_placefolder.text("Vector Embedding Build Started...")
    time.sleep(2)

    # saving FAISS index as a local file
    vectorstore_openai.save_local(file_path)

query = main_placefolder.text_input("Question: ")
if query:
    if os.path.exists(file_path):
        vectorstore = FAISS.load_local(file_path, OpenAIEmbeddings(), allow_dangerous_deserialization=True)
        chain = RetrievalQAWithSourcesChain.from_llm(llm=llm, retriever=vectorstore.as_retriever())
        result = chain({"question": query}, return_only_outputs=True)
        st.header("Answer")
        st.subheader(result["answer"])


