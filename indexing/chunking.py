from langchain_text_splitters import RecursiveCharacterTextSplitter

def chunk_document(text: str, chunk_size: int, overlap_chars: int) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap_chars,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    return splitter.split_text(text)
