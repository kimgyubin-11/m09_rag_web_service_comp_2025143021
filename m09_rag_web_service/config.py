from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
STATIC_DIR = BASE_DIR / "static"

DOC_PATH = DATA_DIR / "oliveyoung_doc.json"
EMD_PATH = DATA_DIR / "embedding_index.json"
ENV_PATH = BASE_DIR / ".env"

CHATBOT_NAME = "피부 타입에 따른 스킨커에&파운데이션 추천 챗봇"
CHATBOT_DESC = "피부 타입과 고민에 맞는 기초 스킨케어와 파운데이션을 함께 추천합니다"

# 임베딩 설정
EMBEDDING_MODEL_NAME = "gemini-embedding-2"
EMBEDDING_DIMENSION = 768
TOP_K = 10

# 유사도 경계치 (실험을 하면서 변화시켜봅니다)
# 너무 크면 결과가 안나올 수 있으며, 최소 0.5 이상이어야 함
MIN_SIMILARITY = 0.5

# 생성 모델 설정
GEMINI_MODEL_NAME = "gemini-3.1-flash-lite"
REJECTION_MESSAGE = "제공된 문서에서는 확인할 수 없습니다."

