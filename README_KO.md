# TENSURE

**희소 텐서 컴파일러 퍼징 프레임워크 — 크래시와 무음 오계산을 자동으로 찾아냅니다.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-127%20passed-brightgreen)]()

> TENSURE (NDSS Fuzzing Workshop 2026) 논문의 **최초 오픈소스 구현** — 제약 기반 퍼징으로 희소 텐서 컴파일러 버그 탐지

[English](README.md)

---

## 왜 TENSURE인가?

희소 텐서 컴파일러(TACO, Finch 등)는 과학 컴퓨팅, 머신러닝, 데이터 분석의 핵심 인프라입니다. 하지만 심각한 버그가 있습니다:

- **TACO**: 유효한 einsum 연산의 ~65%에서 결함 발견 (크래시 + 잘못된 결과)
- **Finch**: 유효한 입력에서 크래시
- 기존 문법 기반 퍼저는 텐서 표현식의 **3.3%만 유효**하게 생성

TENSURE는 **제약 기반 접근법**으로 **100% 의미적 유효성**을 보장하고, **메타모픽 테스팅**으로 무음 오계산까지 잡아냅니다.

*출처: "TENSURE: Fuzzing Sparse Tensor Compilers" — NDSS Fuzzing Workshop 2026*

---

## 작동 방식

```
[1] 제약 기반 Einsum 생성기
    랜덤하지만 유효성이 보장된 아인슈타인 합산 표현식 생성
    (유효성 100% vs 문법 기반 퍼저 3.3%)
              |
              v
[2] 희소 텐서 데이터 생성
    제어된 희소성 패턴으로 텐서 생성
    (Dense, CSR, CSC, COO 포맷)
              |
              v
[3] 메타모픽 변이
    의미 보존 변환 적용:
    - 피연산자 순열 (대수적 교환법칙)
    - 저장 포맷 이질성 (같은 수학, 다른 코드 경로)
              |
              v
[4] 다중 백엔드 실행
    레퍼런스(NumPy)와 타겟 백엔드에서 실행
    (pydata/sparse, opt_einsum, TACO, Finch)
              |
              v
[5] 오라클 비교
    탐지: 크래시, 잘못된 결과, NaN/Inf, 형상 불일치
    설정 가능한 부동소수점 허용 오차
              |
              v
[6] 버그 리포트
    타입과 심각도로 버그 분류
    콘솔 출력 + JSON 리포트
```

### 논문의 핵심 혁신

**제약 기반 생성**: Einsum 표현식은 문맥 의존적(context-sensitive)이라 문법 기반 퍼저는 근본적으로 실패합니다. TENSURE는 생성을 제약 충족 문제로 취급합니다:
- 모든 수축 인덱스는 2개 이상의 입력 텐서에 나타나야 함
- 출력 인덱스는 입력 인덱스의 부분집합이어야 함
- 차원 크기는 인덱스를 공유하는 모든 텐서에서 일관적이어야 함

**메타모픽 테스팅**: 레퍼런스 컴파일러 없이 대수적 성질을 테스트 오라클로 활용:
- **피연산자 순열**: `einsum("ij,jk->ik", A, B)` == `einsum("jk,ij->ik", B, A)`
- **포맷 동등성**: CSR vs CSC vs COO vs Dense에서 동일 연산은 동일 결과여야 함

---

## 빠른 시작

### 설치

```bash
pip install numpy click rich    # 핵심 의존성
pip install sparse              # 선택: pydata/sparse 백엔드
pip install opt_einsum          # 선택: 최적화 수축 백엔드
```

### 퍼징 캠페인 실행

```bash
# 기본: 1000회 반복, NumPy 자체 테스트
tensure fuzz

# 재현성을 위한 시드 지정
tensure fuzz -n 5000 --seed 42

# pydata/sparse를 NumPy 대비 테스트
tensure fuzz -n 2000 -b sparse -o report.json

# 세부 설정
tensure fuzz \
  -n 10000 \
  --max-operands 5 \
  --max-rank 3 \
  --max-dim 8 \
  --mutations 10 \
  --seed 42 \
  -o report.json
```

### 특정 표현식 테스트

```bash
# 행렬 곱
tensure test "ij,jk->ik" -s "3x4,4x5"

# 3D 텐서 수축
tensure test "ijk,jkl->il" -s "2x3x4,3x4x5"

# sparse 백엔드로 테스트
tensure test "ij,jk->ik" -s "10x20,20x15" -b sparse -d 0.1
```

### Python API

```python
from tensure.fuzzer import Fuzzer
from tensure.models import FuzzConfig

config = FuzzConfig(num_iterations=5000, seed=42)
fuzzer = Fuzzer(config)
stats = fuzzer.run()

print(f"{stats.total_bugs}개 버그 발견 ({stats.duration_seconds:.1f}초)")
for bug in stats.bugs:
    print(f"  [{bug.bug_id}] {bug.bug_type.value}: {bug.description}")
```

---

## 지원 백엔드

| 백엔드 | 패키지 | 상태 | 설명 |
|--------|--------|------|------|
| **NumPy** | `numpy` | 항상 사용 가능 | 레퍼런스 오라클 (정답 기준) |
| **pydata/sparse** | `sparse` | 선택 | N차원 희소 배열 (COO, GCXS) |
| **opt_einsum** | `opt_einsum` | 선택 | 최적화된 수축 경로 탐색 |
| **TACO** | `tensora` | 선택 | Tensor Algebra Compiler (C++ 백엔드) |

---

## 뮤테이션 종류

| 변이 | 메타모픽 관계 | 테스트 대상 |
|------|-------------|------------|
| **피연산자 순열** | A*B = B*A (원소별 교환법칙) | 다른 반복 스케줄 |
| **포맷 이질성** | CSR(A)*CSC(B) = Dense(A)*Dense(B) | 포맷별 코드 생성 |

두 변이 모두 **의미 보존** — 출력 차이는 확정된 컴파일러 버그입니다.

---

## 참고 논문

**"TENSURE: Fuzzing Sparse Tensor Compilers"** (NDSS Fuzzing Workshop 2026)
- 논문: [NDSS Symposium](https://www.ndss-symposium.org/ndss-paper/auto-draft-689/)
- 저자: Kabilan Mahathevan, Yining Zhang, Muhammad Ali Gulzar, Kirshanthan Sundararajah (Virginia Tech)

핵심 결과:
- **TACO**: 6시간 동안 14,400 크래시 + 5,758 오계산 버그 발견 (~65% 결함률)
- **Finch**: 6시간 동안 57 크래시 발견
- **100% 유효한 테스트 생성** (문법 기반 퍼저 Grammarinator의 3.3% 대비)

이 프로젝트는 원 저자와 무관한 독립적인 오픈소스 구현입니다.

---

## 기여 & 피드백

이것은 TENSURE 논문의 **최초 오픈소스 구현**입니다!

- **실제 컴파일러 버그 발견?** [이슈를 열어주세요](https://github.com/wjddusrb03/tensure/issues) — 업스트림 보고를 도와드립니다.
- **거짓 양성?** 표현식과 허용 오차 설정을 공유해주세요.
- **새 백엔드?** PyTorch, TensorFlow, JAX 등 PR 환영합니다.

---

## 라이선스

MIT License. [LICENSE](LICENSE) 참조.
