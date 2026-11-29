# HW4 — Design Note (검토용 초안)

> 작성 단계: 구현 전 설계. ChatGPT(GPT-6.2, 2026-11-29)의 설명 및 초안 작성 지원을 받았으며, 학생이 검토·수정하여 확정할 예정. 아직 구현이나 실행 검증을 수행하지 않음.

PySpark RDD를 이용해 무방향 그래프의 삼각형 수를 계산한다. 입력에서 빈 줄과 주석을 제외하고 두 개의 음이 아닌 정수 ID인지 검사한다. 자기 루프를 제거하고 간선을 (min(u,v), max(u,v))로 정규화한 뒤 중복을 제거한다. 정규화 간선 RDD는 간선 수 집계와 후속 계산에 재사용하도록 persist한다.

정규화 간선의 양 끝점에서 (vertex, 1)을 생성하고 reduceByKey로 degree를 구한다. 각 간선에 양 끝점의 degree를 분산 join으로 연결한 뒤 (degree, ID)가 작은 정점에서 큰 정점으로 방향을 설정한다. 방향 간선을 (u, v)로 표현하고 u별 forward neighbor를 그룹화한다. 각 이웃 쌍 v,w의 ID를 정규화한 후보 key에 1을 부여하고 reduceByKey로 후보의 발생 횟수를 보존한다. 실제 간선을 동일한 key와 값 1로 표현하여 join한 후 후보 횟수를 sum한다. 모든 삼각형은 (degree, ID) 순서상 최소 정점에서만 생성되므로 누락과 중복이 없으며, 같은 간선을 공유하는 다른 중심 정점의 후보도 유지된다.

주요 shuffle인 distinct, degree 및 후보 reduceByKey, degree 연결 join, 이웃 groupByKey, 최종 join에 P를 명시하고 실제 파티션 수와 stage task 수를 확인한다. Degree 정렬은 후보 폭증을 완화할 것으로 예상되지만 추가 집계와 join 비용이 발생한다. SparkContext 생성 후 입력 RDD 생성 직전부터 정규화 간선 수와 삼각형 수 계산 완료까지 측정한다. 로컬 toy·경계 조건·com-Amazon 검증 후 AWS com-LiveJournal 전체 그래프를 동일한 코드와 자원 구성에서 P=256, 512 순으로 실행하여 stage, task 및 shuffle 지표를 비교한다. 전체 그래프를 driver로 수집하거나 broadcast하지 않는다.
