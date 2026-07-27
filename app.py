import streamlit as st
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv

load_dotenv()

st.title("Database Course Q&A Chatbot")
st.write("Ask questions about the TUHH Databases course materials.")

@st.cache_resource
def load_chain():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 6})
    return llm, retriever

llm, retriever = load_chain()

question = st.text_input("Your question:")

if question:
    with st.spinner("Searching course materials..."):
        docs = retriever.invoke(question)
        context = "\n\n".join([doc.page_content for doc in docs])

        prompt = f"""Answer the question based on the following context from a Databases course.
The context comes from lecture slides and may be in bullet-point form — synthesize information across multiple passages if needed to form a complete answer.
Only say the context doesn't cover this if there's genuinely no relevant information at all.

Context:
{context}

Question: {question}

Answer:"""

        response = llm.invoke(prompt)
        st.write(response.content)

        with st.expander("Show sources"):
            for i, doc in enumerate(docs):
                st.write(f"**Source {i+1}** (page {doc.metadata.get('page', '?')})")
                st.write(doc.page_content[:300])