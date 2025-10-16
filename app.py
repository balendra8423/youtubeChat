import streamlit as st
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain.prompts import PromptTemplate
from langchain.schema import Document
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

# 🔹 Load environment variables
load_dotenv()

# Streamlit UI
st.set_page_config(page_title="YouTube Q&A (Hugging Face)", page_icon="🎥", layout="centered")
st.title("🎥 Ask Questions from a YouTube Video using Hugging Face")

video_id = st.text_input("Enter YouTube video ID (e.g., Gfr50f6ZBvo):")

if st.button("Process Video") and video_id:
    with st.spinner("Fetching transcript..."):
        try:
            # Try English captions first
            transcript_list = YouTubeTranscriptApi.get_transcript(video_id, languages=["en"])
        except NoTranscriptFound:
            # Try auto-generated English captions
            try:
                generated = YouTubeTranscriptApi.list_transcripts(video_id).find_generated_transcript(["en"])
                transcript_list = generated.fetch()
            except Exception:
                st.error("No English captions (manual or auto-generated) found.")
                st.stop()
        except TranscriptsDisabled:
            st.error("Captions are disabled for this video.")
            st.stop()
        except Exception as e:
            st.error(f"Error fetching transcript: {e}")
            st.stop()

        # Combine text
        transcript = " ".join(chunk["text"] for chunk in transcript_list)
        st.success("✅ Transcript fetched successfully!")

        # Split into chunks
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.create_documents([transcript])
        st.info(f"Transcript split into {len(chunks)} chunks.")

        # Create embeddings using Hugging Face
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

        # Create FAISS vector store
        vector_store = FAISS.from_documents(chunks, embeddings)
        retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

        # Save retriever in session
        st.session_state["retriever"] = retriever
        st.success("✅ Video processed and indexed successfully!")

# 🔍 Question-answer interface
if "retriever" in st.session_state:
    st.subheader("💬 Ask a question about the video")
    question = st.text_input("Your question:")
    if question:
        with st.spinner("Thinking..."):
            retriever = st.session_state["retriever"]
            retrieved_docs = retriever.invoke(question)
            context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)

            # Create prompt template
            prompt = PromptTemplate(
                template="""
                You are a helpful assistant. 
                Answer ONLY from the provided transcript context.
                If context is insufficient, say you don't know.

                Context:
                {context}

                Question:
                {question}
                """,
                input_variables=["context", "question"]
            )

            # Use Hugging Face model for response
            # llm = HuggingFaceEndpoint(
            #     repo_id="mistralai/Mistral-7B-Instruct-v0.2",
            #     temperature=0.4,
            #     max_new_tokens=400
            # )
            llm = HuggingFaceEndpoint(
                    repo_id="meta-llama/Llama-3.1-8B-Instruct",
                    task="text-generation"
                )

            # Combine everything
            parallel_chain = RunnableParallel({
                'context': retriever | RunnableLambda(lambda docs: "\n\n".join(doc.page_content for doc in docs)),
                'question': RunnablePassthrough()
            })

            parser = StrOutputParser()
            main_chain = parallel_chain | prompt | llm | parser

            # Run final chain
            answer = main_chain.invoke(question)

            st.markdown("### 🧠 Answer:")
            st.write(answer)
