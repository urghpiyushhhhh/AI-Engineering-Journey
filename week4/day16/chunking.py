from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter
)

text = """

The detective entered the house just before midnight. The air was thick with tension, and the faint sound of a clock ticking echoed through the empty halls. He moved cautiously, his flashlight cutting through the darkness, revealing the outlines of furniture covered in dust. Each step he took seemed to amplify the silence, making him acutely aware of every creak and groan of the old wooden floors.

the man who did the crime was Jon. Nobody in the village trusted him, but he had a way of slipping through the cracks. The detective had been following a trail of clues that led him to this very house, and he knew that the answers he sought were hidden somewhere within its walls.

The next morning, the detective found a crucial piece of evidence that would change the course of the investigation. It was a small, blood-stained glove tucked away in a drawer, and it bore the initials "J.S." The detective's heart raced as he realized that this could be the breakthrough he had been waiting for.

"""

# =====================================================
# 1. Fixed Size Chunking
# =====================================================

fixed = CharacterTextSplitter(
    separator="",
    chunk_size=100,
    chunk_overlap=0
)

print("=========Fixed Size Chunking:===========")
for i, chunk in enumerate(fixed.split_text(text)):
    print(f"Chunk {i + 1}:\n{chunk}\n================================")

# =====================================================
# 2. Paragraph Chunking
# =====================================================
paragraph = RecursiveCharacterTextSplitter(
    separators="\n\n",
    chunk_size=100,
    chunk_overlap=0,
)
print("=========Paragraph Chunking:===========")
for i, chunk in enumerate(paragraph.split_text(text), 1 ):
    print(f"Chunk {i + 1}:\n{chunk}\n================================")


# =====================================================
# 3. Recursive Chunking
# =====================================================



recursive = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20,
)
print("=========Recursive Chunking:===========")
for i, chunk in enumerate(recursive.split_text(text), 1 ):
    print(f"Chunk {i + 1}:\n{chunk}\n================================")