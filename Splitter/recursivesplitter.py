
from langchain_text_splitters import RecursiveCharacterTextSplitter

text = """
Rohit Gurunath Sharma (born 30 April 1987) is an Indian international cricketer and the former captain of the India national cricket team in all formats of the game. 

He is a right-handed top-order batter. He represents Mumbai in domestic cricket and Mumbai Indians in the Indian Premier League. Sharma was a member of the teams that won the 2007 T20 World Cup, the 2013 ICC Champions Trophy and was the winning captain of the 2024 T20 World Cup and the 2025 ICC Champions Trophy.
"""

splitter = RecursiveCharacterTextSplitter(
     chunk_size=50,
    chunk_overlap=15
)

chunks = splitter.split_text(text)

print(chunks)
print("Total Chunks :", len(chunks)) #total no. of chunks 

# Output:
# [
# 'Rohit Gurunath Sharma (born 30 April 1987) is an', 
# '1987) is an Indian international cricketer and', 
# 'cricketer and the former captain of the India', 
# 'of the India national cricket team in all formats', 
# 'in all formats of the game.', 
# 'He is a right-handed top-order batter. He', 
# 'batter. He represents Mumbai in domestic cricket', 
# 'cricket and Mumbai Indians in the Indian Premier', 
# 'Indian Premier League. Sharma was a member of the', 
# 'member of the teams that won the 2007 T20 World', 
# '2007 T20 World Cup, the 2013 ICC Champions Trophy', 
# 'Trophy and was the winning captain of the 2024', 
# 'of the 2024 T20 World Cup and the 2025 ICC', 
# 'the 2025 ICC Champions Trophy.'
# ]

# Total Chunks : 14
