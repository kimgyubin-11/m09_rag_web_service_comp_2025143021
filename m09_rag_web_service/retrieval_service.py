import math
from embedding_service import create_embedding, prepare_question_for_embedding

# 유사도를 계산하기 위한 코사인 유사도 코드
def cosine_similarity(vector_a, vector_b):
    dot_product = 0
    magnitude_a = 0
    magnitude_b = 0

    for element_a, element_b in zip(vector_a, vector_b):
        dot_product += element_a * element_b
        magnitude_a += element_a * element_a
        magnitude_b += element_b * element_b

    magnitude_a = math.sqrt(magnitude_a)
    magnitude_b = math.sqrt(magnitude_b)

    if magnitude_a == 0 or magnitude_b == 0: return 0.0
    similarity = dot_product / (magnitude_a * magnitude_b)
    return similarity

def retrieve_docs_by_embedding(client, doc_index, question, top_k):
    # [수정] 1. 스킨케어용 질문과 베이스 메이크업용 질문을 각각 임베딩
    skincare_text = prepare_question_for_embedding(f"Skincare 토너 앰플 세럼 크림 수분크림 추천: {question}")
    skincare_embedding = create_embedding(client, skincare_text)

    makeup_text = prepare_question_for_embedding(f"Base Makeup 파운데이션 쿠션 추천: {question}")
    makeup_embedding = create_embedding(client, makeup_text)

    skincare_result = []
    makeup_result = []

    for idx_item in doc_index:
        document = idx_item["document"]
        doc_embedding = idx_item["embedding"]

        # [수정] 카테고리별로 아예 나누어서 각각 유사도 계산
        if document.get("Main Category") == "Skincare":
            sim = cosine_similarity(skincare_embedding, doc_embedding)
            skincare_result.append({"similarity": sim, "document": document})
        else:
            sim = cosine_similarity(makeup_embedding, doc_embedding)
            makeup_result.append({"similarity": sim, "document": document})

    # [수정] 각각 정렬해서 상위 3개씩 따로 뽑은 뒤 두 리스트를 합침
    skincare_result.sort(key=lambda result: result["similarity"], reverse=True)
    makeup_result.sort(key=lambda result: result["similarity"], reverse=True)

    return skincare_result[:3] + makeup_result[:3]

def filter_results_by_similarity(retrieval_results, min_similarity):
    filtered_results = []
    for result in retrieval_results:
        if result["similarity"] >= min_similarity:
            filtered_results.append(result)
    return filtered_results