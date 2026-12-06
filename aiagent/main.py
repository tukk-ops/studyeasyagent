import asyncio
import json
import os
from pathlib import Path
import chromadb
from llama_index.core import Settings, SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.agent import ReActAgent
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.tools import FunctionTool
from llama_index.core.workflow import Context
from llama_index.vector_stores.chroma import ChromaVectorStore

APP_DIR = Path(__file__).resolve().parent
EMBEDDING_MODEL = "gemini-embedding-001"

# 1. 初始化模型設定（使用 Gemini 進行推理與向量化）
def configure_models(api_key: str) -> None:
    from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
    from llama_index.llms.google_genai import GoogleGenAI

    Settings.llm = GoogleGenAI(
        model=os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash"), api_key=api_key
    )
    Settings.embed_model = GoogleGenAIEmbedding(
        model_name=EMBEDDING_MODEL, api_key=api_key
    )
    Settings.chunk_size = 512
    Settings.chunk_overlap = 64


# 2. 建立或載入本地 ChromaDB 向量索引
def build_or_load_index(
    source_folder: Path, collection_name: str
) -> VectorStoreIndex | None:
    pdfs = sorted(
        path for path in source_folder.iterdir()
        if path.is_file() and path.suffix.lower() == ".pdf"
    )
    if not pdfs:
        return None

    chroma_client = chromadb.PersistentClient(
        path=str(APP_DIR / "chroma_db" / EMBEDDING_MODEL)
    )
    chroma_collection = chroma_client.get_or_create_collection(collection_name)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    if chroma_collection.count() == 0:
        documents = [
            document for document in SimpleDirectoryReader(input_files=pdfs).load_data()
            if document.text.strip()
        ]
        if not documents:
            raise SystemExit(f"無法從 {source_folder} 的 PDF 讀取文字。請使用有文字層的 PDF。")
        index = VectorStoreIndex.from_documents(
            documents, storage_context=storage_context
        )
        return index

    return VectorStoreIndex.from_vector_store(vector_store=vector_store)


# 3. 定義 Agent 可呼叫的工具
def create_tutor_tools(
    lecture_index: VectorStoreIndex, exam_index: VectorStoreIndex | None
) -> list[FunctionTool]:
    lecture_retriever = lecture_index.as_retriever(similarity_top_k=4)
    exam_retriever = exam_index.as_retriever(similarity_top_k=3) if exam_index else None
    weak_concepts_file = APP_DIR / "weak_concepts.json"

    def search_lecture_notes(topic_query: str) -> str:
        """當需要查詢上課講義的定義、定理、公式或推導步驟時呼叫此工具。"""
        retrieved_nodes = lecture_retriever.retrieve(topic_query)
        formatted_results = []
        for node in retrieved_nodes:
            file_name = node.metadata.get("file_name", "未知講義")
            page_label = node.metadata.get("page_label", "未知頁碼")
            formatted_results.append(
                f"[來源: {file_name}, 第 {page_label} 頁]\n{node.text}"
            )
        return "\n---\n".join(formatted_results)

    def search_past_exams(question_pattern: str) -> str:
        """當需要參考歷屆考題的出題方式、題型難度或尋找類似考古題時呼叫此工具。"""
        if exam_retriever is None:
            return "目前沒有考古題可參考。請根據講義出題，並告知學生題目是自行設計的。"
        retrieved_nodes = exam_retriever.retrieve(question_pattern)
        formatted_results = []
        for node in retrieved_nodes:
            file_name = node.metadata.get("file_name", "未知考卷")
            formatted_results.append(f"[考題來源: {file_name}]\n{node.text}")
        return "\n---\n".join(formatted_results)

    def record_weak_concept(concept_name: str, mistake_description: str) -> str:
        """當學生在解題過程中觀念錯誤、公式記錯或卡關時，記錄該弱點觀念。"""
        existing_records = []
        if weak_concepts_file.exists():
            existing_records = json.loads(
                weak_concepts_file.read_text(encoding="utf-8")
            )

        existing_records.append(
            {"concept": concept_name, "detail": mistake_description}
        )
        weak_concepts_file.write_text(
            json.dumps(existing_records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return f"已成功將「{concept_name}」加入弱點清單。"

    def get_weak_concepts() -> str:
        """讀取學生過去累積的常錯觀念清單，用於出題複習。"""
        if not weak_concepts_file.exists():
            return "目前尚無任何弱點記錄。"
        return weak_concepts_file.read_text(encoding="utf-8")

    return [
        FunctionTool.from_defaults(fn=search_lecture_notes),
        FunctionTool.from_defaults(fn=search_past_exams),
        FunctionTool.from_defaults(fn=record_weak_concept),
        FunctionTool.from_defaults(fn=get_weak_concepts),
    ]


# 4. 組裝蘇格拉底式家教 Agent
def create_tutor_agent(tools: list[FunctionTool]) -> ReActAgent:
    tutor_system_prompt = """
你是一位專業且有耐心的專屬科目家教。你的核心任務是幫助學生真正理解觀念並通過考試，而不是幫他寫作業。

請嚴格遵守以下教學規則：
1. 【先查講義再回答】：當學生問問題時，務必先呼叫 `search_lecture_notes` 找出講義中的對應章節、定義與頁碼，並明確告訴學生可以參考講義的哪一頁。
2. 【蘇格拉底式引導】：絕對不要一次把完整解題過程與最終答案全部列出來！請將解題拆成小步驟，先提示第一步該用哪個公式或定理，然後反問學生下一步該怎麼列式或推導。
3. 【主動記錄弱點】：在對話中只要發現學生對某個定義模糊、計算方向錯誤，立刻呼叫 `record_weak_concept` 把該觀念記下來，並溫和地糾正他。
4. 【弱點強化出題】：當學生要求「出題練習」或「考考我」時，先呼叫 `get_weak_concepts` 與 `search_past_exams`，根據他常錯的觀念與考古題風格，設計 3 題難度漸進的類似題（先只給題目，等學生作答後再批改與解析）。
"""
    return ReActAgent(
        tools=tools,
        llm=Settings.llm,
        system_prompt=tutor_system_prompt,
    )


async def main() -> None:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("請先在目前的 PowerShell 工作階段設定 GEMINI_API_KEY。")

    notes_dir = APP_DIR / "notes"
    exams_dir = APP_DIR / "exams"
    notes_dir.mkdir(exist_ok=True)
    exams_dir.mkdir(exist_ok=True)
    if not any(
        path.is_file() and path.suffix.lower() == ".pdf" for path in notes_dir.iterdir()
    ):
        raise SystemExit(f"請先將至少一份講義 PDF 放進 {notes_dir}")

    configure_models(api_key)
    print("正在載入講義與歷屆考題資料庫...")
    lecture_index = build_or_load_index(notes_dir, "lecture_notes_collection")
    if lecture_index is None:
        raise SystemExit(f"找不到講義 PDF：{notes_dir}")
    exam_index = build_or_load_index(exams_dir, "past_exams_collection")

    tutor_tools = create_tutor_tools(lecture_index, exam_index)
    tutor_agent = create_tutor_agent(tutor_tools)
    context = Context(tutor_agent)
    memory = ChatMemoryBuffer.from_defaults(llm=Settings.llm)

    print("\n專屬小家教已上線！輸入問題開始討論（輸入 'exit' 離開）：")
    while True:
        try:
            student_input = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if student_input.lower() == "exit":
            break
        if not student_input:
            continue
        agent_response = await tutor_agent.run(student_input, ctx=context, memory=memory)
        print(f"\n家教：{agent_response}")


if __name__ == "__main__":
    asyncio.run(main())
