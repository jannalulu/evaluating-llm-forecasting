from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.environ.get('OPENAI_API_KEY'))

download_file = "file-id-here"
saved_file = "file-name-here.jsonl"

file_response = client.files.content(download_file)

with open(saved_file, "w") as f:
    f.write(file_response.text)

print("File downloaded")