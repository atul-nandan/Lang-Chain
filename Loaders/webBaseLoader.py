from langchain_community.document_loaders import WebBaseLoader

url = "https://www.trivago.in/en-IN?themeId=280&sem_keyword=trivago&sem_creativeid=797064686578&sem_matchtype=e&sem_network=g&sem_device=c&sem_placement=&sem_target=&sem_adposition=&sem_param1=&sem_param2=&sem_campaignid=259742967&sem_adgroupid=123792990431&sem_targetid=kwd-5593367084&sem_location=1007819&cipc=br&cip=9119000005&gad_source=1&gad_campaignid=259742967&gbraid=0AAAAAD6-gN9t3hMYxQehWr4aPbNcZzP1m&gclid=CjwKCAjwyMnNBhBNEiwA-Kcgux2gz3Jl2-VW0tBm2bTYnFYt_QMUCZEIfB4VcKEOGoycrhasDiRrUxoCZc0QAvD_BwE"

loader = WebBaseLoader(url)

docs = loader.load()
print(docs)

# Sample Output :
# [
#  Document(
#    page_content="Example Domain ...",
#    metadata={"source": "https://example.com"}
#  )
# ]


