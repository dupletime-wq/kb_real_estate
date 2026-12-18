# 주간 자동화 (GitHub Actions)

`.github/workflows/tests.yml`은 push와 pull request마다 테스트를, `.github/workflows/weekly_forecast.yml`은 매주 전향 검증 실행을 담당합니다. 이 문서는 무엇이 구현·검증되었고 운영에 어떤 설정이 필요한지를 정리합니다.

## 실행 시각과 그 근거

- 제안된 한국시간 금요일 18시 17분(`17 9 * * 5`)이 아니라 **월·화·수 11시 17분 KST**(`17 2 * * 1,2,3`)로 정했습니다.
- 근거(2026-12-18 확인): KB 데이터허브의 최신 주는 2026-12-14(월요일)이고 허브 자신의 `업데이트일자`도 20261214입니다. KB 주간 시계열의 날짜는 월요일이며, 그 주 자료가 같은 월요일에 이미 공개돼 있었습니다. 금요일에 돌리면 같은 정보를 나흘 늦게 기록하게 됩니다.
- **확인하지 못한 것**: 월요일 몇 시에 공개되는지는 표본이 하나뿐이라 확인하지 못했습니다. 그래서 세 번 반복하고, 실행은 멱등입니다. 새 자료가 없거나 이미 기록한 입력이면 학습도 기록도 하지 않고 1분 안에 끝납니다.
- 한국주택금융공사 통계공표일정표에는 K-HAI가 없어 K-HAI 발표일은 언론 보도로만 확인됩니다(`docs/external_data_sources.md`).

## 실행 단계

1. 워크북 확보 → 2. 파싱 → 3. 허브로 최신 주 보강 → 4. 금리 갱신(ECOS) → 5. 자료 점검 → 6. 후보별 예측·기록 → 7. 만기된 기록 채점·보고서 → 8. 실행 요약

각 단계의 상태(`ok`/`warning`/`failed`/`skipped`)와 소요시간을 `run_summary.json`/`run_summary.md`(`GITHUB_STEP_SUMMARY`에도 기록)에 남깁니다. 전체 상태는 `ok`, `up_to_date`(새 자료 없음), `not_configured`(워크북 출처 미설정), `partial_failure`(일부 후보 실패, 재실행하면 실패한 것만 반복), `failed`입니다.

- **새 자료가 없으면** 기존 데이터를 새 원점으로 다시 기록하지 않습니다(`up_to_date`).
- **허브 장애와 "새 자료 없음"은 다릅니다.** 접속 실패(`unavailable`)는 경고로 남기고 워크북만 사용하며, `no_new_weeks`는 정상입니다. 값 일치 지역이 95% 미만이면(`match_failure`) 허브 주를 쓰지 않고 경고합니다. 지역 노드 매칭과 가격 오차 허용치, 중복 노드 검증은 기존 `hub.py` 그대로입니다.
- **허브로 이어 붙인 기간이 12주를 넘으면 경고, 26주를 넘으면 오류**로 새 기준 워크북 교체를 요구합니다(노드 매칭·행정구역 변경·심리지표 대리 추정이 길어질수록 어긋납니다).
- **금리**: `ECOS_API_KEY`가 있으면 기준금리·CD91을 갱신하고 중복 날짜, 정렬, 단위(0~15%), 하루 변동폭, 과거 값 개정, 직전 스냅샷보다 짧아짐을 검사합니다. 키가 없거나 수집이 실패하거나 검증을 통과하지 못하면 저장소 스냅샷을 쓰고 그 사실을 상태에 남깁니다. **금리가 오래 변하지 않은 것(`last_change`)과 수집이 멈춘 것(`known_through`가 기준일보다 10일 넘게 뒤처짐)을 구분**해 후자는 "변동 없음이 아니라 수집되지 않음"으로 표시합니다. 키는 요청 URL의 일부라 모든 오류 메시지에서 제거하며 로그·CSV·커밋에 나타나지 않습니다.
- 갱신된 금리 파일은 저장소의 `kbforecast/data/`를 건드리지 않고 실행 산출물로만 남습니다(`scripts/update_rates.py`).

## 기본 브랜치에는 쓰지 않습니다

- 새 기록은 데이터 브랜치 `forward-log-data`의 작업 복사본(`data/`)에 쓰고 **아티팩트**(보존 90일)로 올립니다. 아티팩트만으로는 장기 보존이 되지 않습니다.
- 데이터 브랜치로 push하는 단계는 `FORWARD_LOG_PUBLISH=true`(저장소 변수) 또는 수동 실행의 `publish` 입력이 켜졌고 dry-run이 아닐 때만 실행합니다. 기본값은 꺼짐입니다. 기본 브랜치에는 push도 자동 병합도 하지 않습니다.
- 수동 실행(`workflow_dispatch`)은 기본이 `dry_run=true`입니다. dry-run은 로그 디렉터리에 아무것도 쓰지 않고 계산과 보고서까지만 수행합니다.
- 기존 `forecast_log/`는 읽기 전용으로 함께 채점·중복 검사합니다. 공개 범위와 권한(공개 저장소의 데이터 브랜치인지, 별도 비공개 저장소인지)이 정해질 때까지는 아티팩트 검증 단계에 머뭅니다.

## 사용자가 설정해야 하는 것

| 설정 | 종류 | 용도 | 없으면 |
|---|---|---|---|
| `KB_WORKBOOK_URL` | Secret | 기준 워크북을 받을 수 있는 HTTPS 주소(비공개 저장소의 릴리스 자산, 비공개 스토리지의 서명 URL 등) | `not_configured`로 종료(실패 아님) |
| `KB_WORKBOOK_TOKEN` | Secret(선택) | 위 주소에 보낼 Bearer 토큰 | 인증 없이 시도 |
| `ECOS_API_KEY` | Secret | 금리 갱신 | 저장소 스냅샷 사용, 상태에 명시 |
| `FORWARD_LOG_PUBLISH` | Variable | `true`면 데이터 브랜치에 기록을 push | 아티팩트만 남김 |
| 저장소 Actions 권한 | 설정 | 데이터 브랜치에 push하려면 workflow의 쓰기 권한 허용 | push 단계 실패 |

- **원본 XLSX는 저장소에 없고 공개 저장소에 임의로 커밋하지 않습니다.** GitHub Secret 본문에 큰 파일을 넣지도 않습니다. KB 원자료의 재배포 권한을 확인할 수 없으므로 공개 커밋은 피하고, 비공개 위치에서 URL로 받도록 했습니다. 사용자의 로컬 경로(`/root/...`)는 Actions가 접근할 수 없습니다.
- KB가 공식적으로 공개하는 원자료를 자동 수집하는 경로는 이 환경에서 확인하지 못했습니다(허브는 값 일치를 검증하는 후속 주 보강용이지 기준 워크북 대체가 아닙니다).

## 로컬 실행

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python scripts/check_data_freshness.py 20261214_주간시계열.xlsx --hub          # 학습 없이 자료 점검
python scripts/run_weekly.py --workbook 20261214_주간시계열.xlsx --dry-run      # 아무것도 쓰지 않는 예행 실행
python scripts/run_weekly.py --workbook 20261214_주간시계열.xlsx --existing-log-dir forecast_log --log-dir forward_log
python scripts/score_forward.py 20261214_주간시계열.xlsx --log-dir forecast_log --log-dir forward_log
```

## 처리 속도와 공유 예측의 검증 (2026-12-14 워크북, 스레드 1개)

| 단계 | 시간 |
|---|---|
| 워크북 파싱 | 약 6초 |
| 대상별 엔진 적합(앵커 9개, 피처 생성 포함, 서울 금리 보정 포함) | 약 155~190초 |
| 같은 대상의 다른 변형(보정 끈 것, 전세 구간 후보) | 기본 예측을 공유하므로 후처리만, 수 초 |
| `validate_calibration.py` 4회 적합, 변형마다 독립 실행 | 658초 |
| 같은 4회 적합, `base_cache`로 기본 예측 공유 | **379초(−42%)** |

공유 경로가 독립 실행과 같은 결과를 내는지는 두 가지로 확인했습니다.

1. `tests/test_weekly.py::test_variants_that_share_base_predictions_equal_independent_runs`: 합성 패널에서 `current`/`off`/`centered` × 매매·전세의 예측·구간·기준선을 `assert_frame_equal`로 비교하고, 변형 수와 무관하게 대상당 피처 집합 1개와 앵커당 기본 예측 1개만 만들어지는지 확인합니다.
2. 실제 워크북: 공유 경로로 만든 점 예측·구간 요약 144행씩을 독립 실행 결과(`validation_runs/v9_baseline_repro/summary_*.csv`)와 비교하면 표본 수가 모두 같고 모든 지표의 최대 차이가 5×10⁻⁵입니다(CSV가 소수 넷째 자리로 저장되어 생기는 반올림 크기).

`tests/golden/`의 값은 수정하지 않은 v8 코드(커밋 d511d4d)로 만든 합성 패널 결과이며 `target="sale"`(기본) 호출과 `target="jeonse"` 호출이 v8과 같은지 `tests/test_calibration.py`가 확인합니다.
