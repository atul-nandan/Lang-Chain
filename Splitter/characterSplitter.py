
from langchain_text_splitters import CharacterTextSplitter 

text = """
Rohit Gurunath Sharma (born 30 April 1987) is an Indian international cricketer and the former captain of the India national cricket team in all formats of the game. He is a right-handed top-order batter. He represents Mumbai in domestic cricket and Mumbai Indians in the Indian Premier League. Sharma was a member of the teams that won the 2007 T20 World Cup, the 2013 ICC Champions Trophy and was the winning captain of the 2024 T20 World Cup and the 2025 ICC Champions Trophy.
"""

splitter = CharacterTextSplitter(
    separator="", #If the text does not contain that separator, it cannot split, so it returns the whole paragraph, even if it is larger than chunk_size.
    chunk_size=100,
    chunk_overlap=15 # for a chunksize of 100, overlap should be between 10-20 percent
)

chunks = splitter.split_text(text)

print(chunks)
print(len(chunks)) #total no. of chunks 

# Output 
['Rohit Gurunath Sharma (born 30 April 1987) is an Indian international cricketer and the former capt', 'the former captain of the India national cricket team in all formats of the game. He is a right-hand', 'is a right-handed top-order batter. He represents Mumbai in domestic cricket and Mumbai Indians in t', 'ai Indians in the Indian Premier League. Sharma was a member of the teams that won the 2007 T20 Worl', 'e 2007 T20 World Cup, the 2013 ICC Champions Trophy and was the winning captain of the 2024 T20 Worl', 'e 2024 T20 World Cup and the 2025 ICC Champions Trophy.']
6