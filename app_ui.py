import os
from dotenv import load_dotenv
import streamlit as st
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# Load API Key
load_dotenv()

# 1. Get transcript from YouTube
def get_transcripts(video_id):
    try:
        ytt = YouTubeTranscriptApi()
        transcript = ytt.fetch(video_id)
        text = " ".join([chunk["text"] for chunk in transcript])
        return text
    except (TranscriptsDisabled, NoTranscriptFound):
        return None

# 2. Build Vector Store
def build_vectorstore(text):
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_text(text)

    embeddings = OpenAIEmbeddings(
        base_url="https://api.a4f.co/v1",
        model="provider-2/text-embedding-3-small"
    )
    vectorstore = FAISS.from_texts(chunks, embeddings)
    return vectorstore

# 3. Create QA chain
def create_qa_chain(vectorstore):
    llm = ChatOpenAI(
        base_url="https://api.a4f.co/v1",
        model="provider-3/gpt-4o-mini",
        temperature=0
    )
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})

    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        return_source_documents=True
    )
    return qa

# 4. Ask Question with fallback
def ask_question(qa, query):
    result = qa.invoke(query)
    answer = result["result"]
    sources = result["source_documents"]

    if not sources or len(answer.strip()) == 0:
        return "⚠️ Content not available"
    return answer

# ---------------- Streamlit UI ----------------
st.title("🎥 YouTube Transcript Q&A Bot")

video_id = st.text_input("Enter YouTube Video ID (e.g., dQw4w9WgXcQ):")

if st.button("Load Transcript"):
    if video_id:
        with st.spinner("Fetching transcript..."):
            transcript = get_transcripts(video_id)

        if not transcript:
            st.error("⚠️ Transcript not available for this video.")
        else:
            st.success("✅ Transcript loaded! Now ask your questions below.")
            st.session_state["vectorstore"] = build_vectorstore(transcript)
            st.session_state["qa"] = create_qa_chain(st.session_state["vectorstore"])

if "qa" in st.session_state:
    query = st.text_input("Ask a question about the video:")
    if query:
        with st.spinner("Thinking..."):
            answer = ask_question(st.session_state["qa"], query)
        st.markdown(f"**Answer:** {answer}")
