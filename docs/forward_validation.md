# 전향 검증 (forward validation) 설계와 운영

과거 자료로 고른 모델의 백테스트 성적은 선택 편향을 피할 수 없습니다. 결과가 나오기 **전에** 기록한 예측을 나중에 채점하는 것만이 선택과 무관한 증거입니다. 이 문서는 그 기록의 무결성 규칙과 채점 규칙을 정리합니다. 구현은 `kbforecast/forecastlog.py`, `forwardreport.py`, `hashing.py`, `weekly.py`입니다.

## 기록 단위와 파일

한 번의 기록은 원점(origin) × 대상(`sale`/`jeonse`) × 변형(variant)마다 두 파일입니다.

```
<원점>_<대상>_<변형>_<모델사양해시8>_<입력해시8>.csv    지역 × 예측기간별 예측·구간·기준선·기록 당시 원점 지수값
<원점>_<대상>_<변형>_<모델사양해시8>_<입력해시8>.json   메타데이터이자 완료 표시 (CSV의 SHA-256 포함)
```

| 메타데이터 | 설명 |
|---|---|
| `model_spec_hash` | 모델 **사양**의 해시: 엔진 버전, 대상, 피처 목록, Ridge·HGB 설정 전체, 블렌드 가중치, 외부 피처와 변환, 서울 금리 보정·drift·구간(conformal·완충·최소 폭) 설정, 학습창, 재학습 주기, 평가 간격, 시드, 데이터 정책 버전. 새 원점이 와도, 금리 값이 바뀌어도, 계수가 다시 추정돼도 변하지 않습니다 |
| `input_snapshot_hash` | 실행에 쓴 **입력**의 해시: KB 가격·심리지표·관측 마스크(워크북과 허브 주를 **내용**으로 해시), 원점 시점까지의 금리 자료, 후보별 추가 외부 입력 |
| `common_input_hash` / `extra_input_hash` | 입력 해시를 둘로 나눔. 외부 피처를 일부러 추가한 후보는 `extra_input_hash`만 다르므로, 같은 KB 원자료를 쓴 비교임을 확인할 수 있습니다 |
| `origin`, `logged_at_utc`, `collected_at_utc`, `kind` | 원점, 기록 시각, 자료 수집 시각, `prospective`/`retrospective`/`backfill` |
| `data_last_date`, `rate_last_date`, `cd_last_date`, `external_latest_release` | 사용한 자료의 최신일 |
| `region_count`, `forecast_count`, `skipped_regions` | 기록한 지역·예측 수, 예측하지 못한 지역과 사유 |
| `proxied_scopes`, `hub_applied`, `provenance` | 허브 주를 썼는지, 허브에 없어 서울·전국 변화로 추정한 심리지표 범위, 허브 내용 해시 |
| `new_data`, `runtime_seconds`, `git_commit` | 신규 원점 여부, 후보별 실행시간, 커밋과 dirty 상태 |

허브의 기존 지문(`<워크북 해시>+hub<마지막 날짜>`)은 같은 날짜의 값이 수정돼도 변하지 않았습니다. 지금은 추가된 가격·심리지표·관측 마스크·대리 추정 여부를 정규화해 내용 해시를 지문 뒤에 붙입니다. `tests/test_hub.py`와 `tests/test_forecastlog.py`가 이를 확인합니다.

## 중복, 개정판, 일대일 대응

- 같은 원점·대상·변형·모델 사양·입력은 **다시 실행해도 기록하지 않습니다**(`이미 기록됨`). 이전 형식 파일(`<원점>_<자료 id>.csv` 등)도 같은 원점·대상·변형·워크북이면 같은 기록으로 봅니다.
- 같은 날짜의 값이 개정되어 입력 해시가 달라지면 **별도 파일**로 남습니다. 기존 파일은 수정하지 않습니다.
- 한 키(원점·대상·변형·지역·기간)에 자료 버전이 여럿이면 `select_data_version`이 정책(기본 `first` = 먼저 기록된 것)으로 하나만 고릅니다. 헤드라인 성적은 첫 기록, 개정판은 따로 보고하며 어느 쪽도 이중 집계하지 않습니다. 임의로 첫 행만 고르지 않습니다.
- `compare_variants`는 `merge(validate="one_to_one")`로 짝짓습니다. 두 변형의 공통 KB 입력 해시가 다르면(둘 다 알려져 있는데 다름) 그 쌍은 비교에서 제외하고 개수를 `result.attrs`에 남깁니다. 기록되기 전 형식의 파일은 해시가 없어 짝지을 수는 있되 검증되지 않은 것으로 취급합니다.

## 쓰기의 원자성과 복구

CSV → JSON 순서로, 각각 임시 이름에 쓰고 `fsync` 한 뒤 이름을 바꿉니다. JSON이 완료 표시이므로 CSV만 있거나 JSON만 있는 상태는 중단된 실행입니다. `load_log`는 그런 파일과 CSV 해시가 JSON과 다른 파일을 **읽지 않고**, `recover_log_dir(apply=True)`가 `_incomplete/`로 옮깁니다(삭제하지 않음). 완료된 기록은 건드리지 않습니다. `dry_run`은 아무것도 쓰지 않습니다.

## 전향 기록의 자격

- 기록 시각이 예측 **목표일 이전**이고 `kind`가 `prospective`인 행만 전향 성적에 들어갑니다. 원점보다 4주 넘게 지나 기록한 파일은 `retrospective`로 표시됩니다. 과거 누락 주차를 나중에 복원하면 `backfill`로 기록하고 정식 성적에서 제외합니다.
- 기존 `2026-09-21`, `2026-12-14` 기록은 수정하지 않았고, 전향 기록으로 소급 등록한 것이 없습니다.

## 채점 규칙

실제 관측된 원점·만기 가격에서만 채점합니다.

- 0 이하, NaN, 무한대 가격 제외; 직전 값 이월(forward-fill)로 채운 가격 제외; 종료된 지역의 가상 가격 제외
- 매매·전세 관측 마스크 분리(전세 행은 전세 지수와 전세 마스크로 채점)
- 만기 전 예측 제외(`immature`), 사유는 `invalid_reason`에 남김
- 기록 당시의 원점 지수값(`origin_value`)을 보존해 **기록 기준**(`y`)과 **현재 개정 기준**(`y_current`)을 구분. 기록 당시 값과 현재 값이 다르면 `origin_revised`
- 한 원점의 모든 지역에서 기록 값과 현재 값이 공통 배율로 다르면(지수 리베이스) 그 원점은 채점하지 않음

## 결과 파일과 표본 부족

`scripts/score_forward.py`(또는 주간 실행)가 `forward_summary.csv`, `forward_by_region.csv`, `forward_by_horizon.csv`, `forward_by_period.csv`, `forward_paired_comparison.csv`, `forward_interval_summary.csv`, `forward_data_quality.json`, `forward_report.md`를 만듭니다. 지역·기간·변형별로 원점 수, 성숙·미만기·무효 건수, MAE·RMSE·편향·방향 적중률, 구간 적중률·평균 폭·중앙 폭·Winkler 점수·하단/상단 이탈률, `current`·`off`·무변화 대비 개선율을 담습니다.

성숙한 **원점**이 12개(`MIN_ORIGINS_FOR_INFERENCE`) 미만이면 표에 `insufficient`를 달고 보고서 첫머리에 표본 부족을 명시하며 우열을 말하지 않습니다. 같은 시장 국면과 겹치는 예측기간 때문에 적은 원점의 결과는 실제보다 훨씬 많은 정보를 담은 것처럼 보입니다.

## 변형(후보) 관리

`forward_candidates.json`의 `enabled`에 있는 후보만 매주 실행합니다. 지금은 `current`, `off`(v8 보정 끈 같은 엔진), `jeonse-centered`(전세 구간 후보)의 다섯 조합입니다. 연구 후보는 `docs/research_v9.md`의 채택 기준을 통과해 전향 검증 대상으로 선정된 뒤에만 추가합니다. `current`와 `off`·`jeonse-centered`는 학습한 기본 예측을 공유하고 후처리만 다르므로 한 번만 학습합니다(`fit_engine(base_cache=...)`). 공유 경로와 독립 실행이 같은 결과를 내는지는 `tests/test_weekly.py`가 비교합니다.
