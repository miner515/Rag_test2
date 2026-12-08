import streamlit as st
import tiktoken
from loguru import logger
from operator import itemgetter

from langchain_core.messages import ChatMessage
from langchain_community.chat_models import ChatOllama

from langchain.document_loaders import PyPDFLoader
from langchain.document_loaders import Docx2txtLoader
from langchain.document_loaders import UnstructuredPowerPointLoader

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain_core.output_parsers import StrOutputParser

from langchain.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langserve import RemoteRunnable

# ★ [history 추가] 앞 예제(streamlit_test3)에서 사용한 대화 기억 모듈
from langchain_core.prompts import MessagesPlaceholder
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

# ★ [history 추가] LLM 에 넘길 이전 대화 최대 개수 (질문+답변 1쌍 = 2개)
#   너무 길면 Ollama 의 컨텍스트(num_ctx)를 넘어서 앞부분이 잘리므로 최근 대화만 전달
MAX_HISTORY = 10

def tiktoken_len(text):
    tokenizer = tiktoken.get_encoding("cl100k_base")
    tokens = tokenizer.encode(text)
    return len(tokens)

def get_text(docs):

    doc_list = []

    for doc in docs:
        file_name = doc.name  # doc 객체의 이름을 파일 이름으로 사용
        with open(file_name, "wb") as file:  # 파일을 doc.name으로 저장
            file.write(doc.getvalue())
            logger.info(f"Uploaded {file_name}")
        if '.pdf' in doc.name:
            loader = PyPDFLoader(file_name)
            documents = loader.load_and_split()
        elif '.docx' in doc.name:
            loader = Docx2txtLoader(file_name)
            documents = loader.load_and_split()
        elif '.pptx' in doc.name:
            loader = UnstructuredPowerPointLoader(file_name)
            documents = loader.load_and_split()

        doc_list.extend(documents)
    return doc_list

def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=100,
        length_function=tiktoken_len
    )
    chunks = text_splitter.split_documents(text)
    return chunks

def get_vectorstore(text_chunks):
    embeddings = HuggingFaceEmbeddings(
                                        model_name="jhgan/ko-sroberta-multitask",
                                        model_kwargs={'device': 'cpu'},
                                        encode_kwargs={'normalize_embeddings': True}
                                        )
    vectordb = FAISS.from_documents(text_chunks, embeddings)

    return vectordb

# ★ [history 추가] session_id 별 대화 history 객체를 session_state 의 store 에 저장/반환
def get_session_history(session_ids: str) -> BaseChatMessageHistory:
    if session_ids not in st.session_state["store"]:
        st.session_state["store"][session_ids] = ChatMessageHistory()
    return st.session_state["store"][session_ids]

# ★ [history 추가] 이전 대화 중 최근 MAX_HISTORY 개만 잘라서 LLM 에 전달
def trim_history(x):
    return x["history"][-MAX_HISTORY:]

def main():

    global retriever

    st.set_page_config(
    page_title="Streamlit_remote_RAG",
    page_icon=":books:")

    st.title("_RAG_test5 :red[Q/A Chat]_ :books:")

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    #채팅 대화기록을 점검
    if "store" not in st.session_state:
        st.session_state["store"] =dict()


    def print_history():
        for msg in st.session_state.messages:
            st.chat_message(msg.role).write(msg.content)

    def add_history(role, content):
        st.session_state.messages.append(ChatMessage(role=role, content=content))

    if "processComplete" not in st.session_state:
        st.session_state.processComplete = None

    if "retriever" not in st.session_state:
        st.session_state.retriever = None

    with st.sidebar:
        uploaded_files =  st.file_uploader("Upload your file",type=['pdf','docx'],accept_multiple_files=True)
        process = st.button("Process")

        # ★ [history 추가] 대화 기록 초기화 버튼
        clear_btn = st.button("대화 기록 초기화")

    # ★ [history 추가] 대화가 저장/연결될 세션 ID (앞 예제와 동일하게 "abc123")
    #   Streamlit 의 session_state 는 브라우저 접속마다 따로 생기므로 사용자끼리 대화가 섞이지 않음
    session_id = "abc123"

    # ★ [history 추가] 화면에 보이는 대화 + LLM 이 기억하는 대화(store) 를 같이 지움
    if clear_btn:
        st.session_state["messages"] = []
        if session_id in st.session_state["store"]:
            del st.session_state["store"][session_id]
        st.rerun()

    if process:

        files_text = get_text(uploaded_files)
        text_chunks = get_text_chunks(files_text)
        vectorstore = get_vectorstore(text_chunks)
        retriever = vectorstore.as_retriever(search_type = 'mmr', vervose = True)
        st.session_state['retriever'] =retriever

        st.session_state.processComplete = True

    if 'messages' not in st.session_state:
        st.session_state['messages'] = [{"role": "assistant",
                                        "content": "안녕하세요! 주어진 문서에 대해 궁금하신 것이 있으면 언제든 물어봐주세요!"}]

    def format_docs(docs):
    # 검색한 문서 결과를 하나의 문단으로 합쳐줍니다.
        return "\n\n".join(doc.page_content for doc in docs)

    # ★ [history 추가] RAG 프롬프트를 system / history / user 3부분으로 나눔
    RAG_SYSTEM_TEMPLATE = """당신은 동서울대학교 컴퓨터소프트웨어과 안내 AI 입니다.
                            검색된 문맥과 이전 대화 내용을 사용하여 질문에 맞는 답변을 30단어 이내로 하세요.
                            답을 모른다면 모른다고 답변하세요."""

    RAG_USER_TEMPLATE = """Question: {question}
                          Context: {context}
                          Answer:"""

    print_history()

    if user_input := st.chat_input("메세지를 입력해 주세요"):
        #사용자가 입력한 내용
        add_history("user", user_input)
        st.chat_message("user").write(f"{user_input}")
        with st.chat_message("assistant"):

            # ★ ngrok 에서 발급받은 본인 도메인으로 변경 (끝에 /llm/ 유지)
            llm = RemoteRunnable("https://reclining-lying-graded.ngrok-free.dev/llm/")
            chat_container = st.empty()

            if  st.session_state.processComplete==True:
                prompt1 = ChatPromptTemplate.from_messages(
                    [
                        ("system", RAG_SYSTEM_TEMPLATE),
                        # 대화 기록을 변수로 사용, history가 MessageHistory의 key가 됨
                        MessagesPlaceholder(variable_name="history"),
                        ("user", RAG_USER_TEMPLATE),
                    ]
                )

                retriever = st.session_state['retriever']
                # 체인을 생성합니다.
                rag_chain = (
                    {
                        "context": itemgetter("question") | retriever | format_docs,
                        "question": itemgetter("question"),
                        "history": trim_history,
                    }
                    | prompt1
                    | llm
                    | StrOutputParser()
                )

                # ★ [history 추가] 체인에 대화 기억 기능 연결
                chain_with_memory = RunnableWithMessageHistory(
                    rag_chain,
                    get_session_history,
                    input_messages_key="question",
                    history_messages_key="history",
                )

                answer = chain_with_memory.stream(
                    {"question": user_input},
                    config={"configurable": {"session_id": session_id}},
                )
                chunks = []
                for chunk in answer:
                    chunks.append(chunk)
                    chat_container.markdown("".join(chunks))
                add_history("ai", "".join(chunks))

            else:
                prompt2 = ChatPromptTemplate.from_messages(
                    [
                        ("system", "질문에 대하여 간결하게 답변해 주세요."),
                        # 대화 기록을 변수로 사용, history가 MessageHistory의 key가 됨
                        MessagesPlaceholder(variable_name="history"),
                        ("user", "{question}"),
                    ]
                )

                # 체인을 생성합니다.
                chain = RunnablePassthrough.assign(history=trim_history) | prompt2 | llm | StrOutputParser()

                # ★ [history 추가] 체인에 대화 기억 기능 연결
                chain_with_memory = RunnableWithMessageHistory(
                    chain,
                    get_session_history,
                    input_messages_key="question",
                    history_messages_key="history",
                )

                answer = chain_with_memory.stream(
                    {"question": user_input},
                    config={"configurable": {"session_id": session_id}},
                )
                chunks = []
                for chunk in answer:
                    chunks.append(chunk)
                    chat_container.markdown("".join(chunks))
                add_history("ai", "".join(chunks))

if __name__ == '__main__':
    main()
