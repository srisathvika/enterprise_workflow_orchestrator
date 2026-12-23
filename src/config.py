import os
from dotenv import load_dotenv
load_dotenv()
DATASET_ID=os.getenv('HF_DATASET_ID','ma-pmo/jira-release-slip')
DATASET_CONFIG=os.getenv('HF_DATASET_CONFIG','k14')
TRAIN_LIMIT=int(os.getenv('HF_TRAIN_LIMIT','5000'))
TEST_LIMIT=int(os.getenv('HF_TEST_LIMIT','2000'))
OLLAMA_MODEL=os.getenv('OLLAMA_MODEL','qwen2.5:3b')
OLLAMA_HOST=os.getenv('OLLAMA_HOST','http://localhost:11434')
