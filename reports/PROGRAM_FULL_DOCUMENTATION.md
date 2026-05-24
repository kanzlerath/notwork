# Полная документация программы WILDTRACK Re-ID

Дата ревью: 18 мая 2026  
Активная рабочая директория: `/Users/ppp/Desktop/nick/Week1/diploma`

## 1. Назначение программы

Программа решает задачу повторной идентификации людей между несколькими камерами WILDTRACK. Основной сценарий: загрузить датасет, получить bounding boxes людей, извлечь embedding-векторы, найти пары одного человека между камерами, сохранить результаты по отдельным запускам и сравнить качество при разных параметрах модели.

Программа рассчитана на два режима работы:

1. Web-интерфейс для интерактивной проверки кадров, боксов, Re-ID пар, метрик, графиков, отчетов и обучения.
2. CLI-режим для воспроизводимой пакетной обработки, сборки crop dataset и обучения модели.

Проект не использует отдельную базу данных. Все результаты пишутся в файловую систему: `outputs/`, `outputs/runs/`, `runs/`, `tmp/`, `data/reid_wildtrack/`.

## 2. Активные файлы проекта

Основной код находится в корне проекта, `app/`, `src/` и `scripts/`:

```text
main.py                         # CLI entrypoint и запуск web
config.py                       # параметры по умолчанию
requirements.txt                # зависимости
app/web.py                      # HTTP API, web pipeline, отчеты, training jobs
app/static/index.html           # весь web UI, CSS и клиентская логика
src/pipeline.py                 # CLI Re-ID pipeline
src/models.py                   # dataclass-модели bbox, detection, frame sample
src/video_input/                # загрузка WILDTRACK frames/video
src/detection/                  # annotation detector и YOLO detector
src/preprocessing/              # resize/crop/preprocess
src/tracking/                   # локальные track id
src/embedding/                  # OSNet/Siamese extractor
src/matching/                   # top-k matching и threshold logic
src/evaluation/                 # TP/FP/FN, Precision/Recall/F1, Rank-k
src/storage/                    # запись outputs
src/visualization/              # bbox и match-pair изображения
src/utils/                      # summary metrics
scripts/build_reid_dataset.py   # экспорт crop dataset
scripts/train_reid.py           # OSNet triplet/softmax fine-tune
scripts/train_siamese.py        # явное Siamese-обучение
scripts/evaluate.py             # CLI evaluation по outputs
```

В корне также есть архивы и старые копии (`Diploma_reid/`, `*.zip`, `.drawio`). Они не участвуют в запуске активного приложения. Я их не удалял, потому что это пользовательские артефакты/архивы, а не мусор текущего runtime.

## 3. Быстрый запуск

Установка зависимостей:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Запуск web:

```bash
python main.py web
```

URL:

```text
http://127.0.0.1:8000
```

Пакетная обработка одного кадра по WILDTRACK-разметке:

```bash
python main.py process \
  --dataset_path Wildtrack \
  --output_dir outputs \
  --frame_start 0 \
  --frame_end 0 \
  --camera_ids C1,C2,C3,C4,C5,C6,C7 \
  --detection_source annotations \
  --embedding_mode reid \
  --similarity_threshold 0.65 \
  --top_k 5
```

## 4. Ожидаемая структура WILDTRACK

```text
Wildtrack/
├── Image_subsets/
│   ├── C1/
│   ├── C2/
│   ├── C3/
│   ├── C4/
│   ├── C5/
│   ├── C6/
│   └── C7/
├── annotations_positions/
│   └── *.json
├── cam1.mp4
├── cam2.mp4
├── ...
└── cam7.mp4
```

`WildtrackDataset` ищет `Image_subsets` и `annotations_positions`. Если структура не найдена, приложение возвращает понятную ошибку в web/API.

## 5. Архитектура обработки

Основной поток обработки:

```text
WILDTRACK frame/video
  -> ImagePreprocessor
  -> AnnotationPersonDetector или PersonDetector(YOLO)
  -> ObjectTracker
  -> crop person bbox
  -> EmbeddingExtractor
  -> EmbeddingMatcher
  -> ResultWriter
  -> ReIDEvaluator
  -> web report / outputs view
```

### 5.1 Загрузка кадров

`src/video_input/wildtrack_loader.py` загружает изображения из WILDTRACK и аннотации. После ревью исправлен off-by-one: `iter_frames(..., frame_end=None)` теперь проходит все кадры, включая последний, а не теряет последнюю позицию.

`app/web.py` также умеет читать mp4 через временные кадры в `tmp/video_frames`. При старте и остановке web-сервера временные кадры очищаются через `cleanup_session_files()`.

### 5.2 Детекция людей

Есть два источника bbox:

1. `annotations` - использует WILDTRACK-разметку. Это основной режим для стабильного тестирования качества Re-ID.
2. `yolo` - запускает Ultralytics YOLO по изображению. Этот режим зависит от веса `yolov8*.pt` и качества детектора.

Для отчета и сравнения моделей лучше использовать `annotations`, потому что в этом режиме ошибка детекции не смешивается с ошибкой Re-ID.

### 5.3 Tracking

`ObjectTracker` выдает локальные track id по камере и кадру. Для WILDTRACK-разметки сохраняются `person_id` и `position_id`, если они доступны. Эти поля используются для evaluation и определения true/false pair.

### 5.4 Embedding extraction

`EmbeddingExtractor` поддерживает два режима:

1. `reid` - OSNet через `torchreid`, embedding dimension 512.
2. `baseline` - HSV histogram fallback, используется как аварийный режим без нейросетевой Re-ID модели.

Для `reid` crop приводится к RGB, resize `128x256`, ImageNet normalization, затем проходит через OSNet/Siamese wrapper. Итоговый embedding L2-нормализуется.

### 5.5 Matching

`EmbeddingMatcher` строит top-k кандидатов по gallery:

- исключает кандидатов из той же камеры;
- считает `euclidean_distance`;
- считает `cosine_similarity`;
- сортирует по выбранной метрике;
- сохраняет `top_k`;
- считает `is_match` по threshold.

Для cosine match считается положительным, если:

```text
similarity >= similarity_threshold
```

Для euclidean:

```text
distance <= distance_threshold
```

Важный момент: кандидат и match не одно и то же. `top_k` хранит ранжированный список кандидатов, а `is_match=true` означает, что лучший кандидат прошел threshold.

## 6. Механика Re-ID пар и кандидатов

Каждая обработанная crop-картинка становится query для уже накопленной gallery. Для query формируется список `top_k` кандидатов из других камер. В `matches.json` пишется:

```json
{
  "query_camera_id": "C3",
  "query_frame_id": "00000000",
  "query_track_id": 11,
  "query_person_id": 12,
  "query_crop_path": "...jpg",
  "best_match": {
    "camera_id": "C2",
    "track_id": 17,
    "person_id": 15,
    "distance": 0.602,
    "similarity": 0.819,
    "is_match": true
  },
  "top_k": [],
  "is_match": true
}
```

В web-интерфейсе пары не смешиваются между запусками. У каждого запуска есть `run_id`, дата-время и параметры поиска. В селекторе запусков отображаются дата, id, модель, threshold и `top_k`.

Для визуальной проверки сохраняются изображения match-pair. Текст поверх картинок убран: метаданные выводятся рядом в панели выбранной пары, чтобы изображение не перекрывалось подписями.

## 7. Изоляция запусков

Web-обработка пишет результаты в:

```text
outputs/runs/<run_id>/
```

Пример:

```text
outputs/runs/1779117932_reid_osnet_x1_0_wildtrack_siamese_478f16e3/
├── run.json
├── detections/detections.json
├── crops/*.jpg
├── embeddings/*.npy
├── matches/matches.json
├── match_pairs/*.jpg
├── match_pairs/true_positive/*.jpg
├── match_pairs/false_positive/*.jpg
└── metrics/
    ├── metrics.csv
    ├── summary.json
    ├── evaluation.json
    ├── evaluation.csv
    ├── evaluation_details.json
    ├── calibration.json
    ├── calibration.csv
    └── testing_report.html
```

`run.json` фиксирует параметры запуска:

- причина запуска;
- дата/время;
- `embedding_mode`;
- `model_name`;
- `model_path`;
- `metric`;
- `similarity_threshold`;
- `distance_threshold`;
- `top_k`.

Это решает проблему перемешивания результатов: сравнение разных моделей или threshold идет через отдельные run-директории.

CLI-режим по умолчанию пишет в плоский `outputs/`. После ревью `ResultWriter.clear()` больше не удаляет `outputs/runs`, поэтому CLI-запуск не стирает историю web-запусков.

## 8. Web-интерфейс

Web UI находится в `app/static/index.html`. Он сделан без React/Vite, как статическая HTML-страница с CSS и vanilla JS.

Основные зоны:

1. Левая панель - последовательность действий: загрузить данные, настроить обработку, запустить обработку, проверить результат.
2. Вкладка `Камеры и outputs` - кадры камер, bbox, статистика, outputs, пары, журнал, файлы, отчет.
3. Вкладка `Обучение` - сбор crop dataset, запуск обучения, прогресс, параметры, loss-график, лог.

После ревью исправлено:

- заголовок рабочей области меняется на `Камеры` / `Обучение`;
- вкладки изолированы, обучение не видно во вкладке камер;
- на мобильной ширине убрана горизонтальная прокрутка;
- outputs не подгружается на пустой странице автоматически до загрузки датасета;
- после batch-обработки текущий кадр не пересчитывается повторно и не дублирует результаты;
- bbox перерисовываются после загрузки изображений, поэтому не пропадают из-за позднего `img.onload`.

## 9. Обучение модели

Обучение добавлено как отдельный функциональный слой поверх текущей обработки. Оно не ломает inference pipeline: сначала можно пользоваться готовыми весами, затем собрать crop dataset, обучить модель и подключить новый checkpoint.

### 9.1 Сбор crop dataset

Команда:

```bash
python main.py build-reid-dataset \
  --dataset_path Wildtrack \
  --reid_data_dir data/reid_wildtrack \
  --train_ratio 0.7 \
  --frame_step 1 \
  --clear_reid_data
```

Результат:

```text
data/reid_wildtrack/
├── bounding_box_train/
├── query/
└── bounding_box_test/
```

Имена файлов совместимы с `torchreid`: `pid_c<camera>_...jpg`.

### 9.2 Siamese-обучение

Основной режим обучения - явная сиамская схема:

```bash
python main.py train-siamese \
  --reid_data_dir data/reid_wildtrack \
  --trained_weights tmp/torch/checkpoints/osnet_x1_0_wildtrack_siamese.pt \
  --max_epoch 30 \
  --batch_size 8 \
  --lr 0.0001 \
  --pairs_per_epoch 4000
```

Что происходит:

- из `bounding_box_train` собираются положительные и отрицательные пары;
- обе картинки проходят через один общий OSNet backbone;
- embedding нормализуется;
- оптимизируется `CosineEmbeddingLoss`;
- в лог пишутся epoch, step и loss;
- checkpoint сохраняется в `tmp/torch/checkpoints/...pt`.

Параметры:

- `max_epoch` - число эпох;
- `batch_size` - размер batch;
- `pairs_per_epoch` - сколько пар формировать на эпоху;
- `lr` - learning rate;
- `gpu` - использовать CUDA, если доступна.

### 9.3 Альтернативное OSNet fine-tune

Дополнительно оставлен стандартный `torchreid` fine-tune:

```bash
python main.py train-reid \
  --reid_data_dir data/reid_wildtrack \
  --trained_weights tmp/torch/checkpoints/osnet_x1_0_wildtrack.pt \
  --loss triplet \
  --max_epoch 30 \
  --batch_size 32
```

Этот режим не является сиамским в строгом смысле. Для дипломной постановки, где нужна сиамская сеть, использовать нужно `train-siamese`.

### 9.4 Логи и параметры обучения

Web-запуски обучения пишут:

```text
runs/reid_jobs/*.log
runs/reid_jobs/*.json
```

Sidecar JSON фиксирует:

- тип задачи: `build-dataset` или `train`;
- режим обучения: `siamese`, `triplet`, `softmax`;
- путь к data root;
- путь к checkpoint;
- epochs;
- batch size;
- learning rate;
- pairs per epoch;
- статус;
- return code;
- последние строки лога;
- parsed loss metrics.

После ревью добавлен fallback: если у старого лога нет `.json` sidecar, web все равно подхватывает старый `.log`, парсит loss и показывает запуск в таблице обучения.

## 10. Метрики

Evaluation считает:

- `TP`;
- `FP`;
- `FN`;
- `Precision`;
- `Recall`;
- `F1-score`;
- `Rank-1`;
- `Rank-5`;
- `avg_processing_time`;
- `evaluable_queries`;
- `matches_count`;
- `detections_count`.

Расчет:

```text
Precision = TP / (TP + FP)
Recall    = TP / (TP + FN)
F1        = 2 * Precision * Recall / (Precision + Recall)
Rank-1    = доля query, где первый кандидат имеет тот же identity
Rank-5    = доля query, где правильный identity есть в первых 5 кандидатах
```

Ground truth определяется через `person_id`, затем `global_id`, затем `position_id`. Query учитывается в evaluation только если у этого identity есть cross-camera positive.

`mAP` намеренно не заявлен как готовая метрика: для него нужен отдельный строгий query/gallery protocol. В текущем коде есть top-k ranking, но не полный mAP-протокол.

## 11. Графики и отчет

Для каждого output run формируется HTML-отчет:

```text
outputs/runs/<run_id>/metrics/testing_report.html
```

Отчет оформлен как печатный документ:

- A4 layout;
- Times New Roman;
- заголовки разделов;
- таблицы с подписями;
- figure/table captions;
- блок параметров запуска;
- таблица метрик;
- сравнение запусков;
- histogram/bar sections.

В web этот отчет доступен на вкладке `Отчет`.

Графики и распределения:

- histogram similarity;
- histogram distance;
- histogram processing time;
- counts по статусам пар;
- counts по направлениям камер;
- mean/std/min/max по similarity;
- mean/std/min/max по distance;
- mean/std/min/max по processing time;
- таблица сравнения run по Precision/Recall/F1/Rank-k/time.

## 12. API web-сервера

Основные GET endpoints:

```text
/                         # UI
/api/load                 # загрузка WILDTRACK image dataset
/api/frame                # обработка image frame
/api/video/load           # загрузка mp4-источника
/api/video/frame          # обработка video frame
/api/video/batch          # batch video processing
/api/outputs              # summary по outputs/run
/api/reid/config          # применить Re-ID настройки
/api/reid/build-dataset   # запустить сбор crop dataset
/api/reid/train           # запустить обучение
/api/reid/job-status      # статус фоновой training/build задачи
/api/evaluate             # пересчитать metrics/evaluation
/api/calibrate            # перебор similarity threshold
/api/match-pair           # отдать изображение пары
/api/report               # отдать HTML-отчет
/image                    # кадр WILDTRACK
/video-image              # временный video frame
```

Сервер: `ThreadingHTTPServer`. Для локального однопользовательского workflow этого достаточно. При многопользовательском использовании нужна отдельная синхронизация состояния pipeline и job-очередь.

## 13. CLI-команды

### Web

```bash
python main.py web
```

### Processing

```bash
python main.py process \
  --dataset_path Wildtrack \
  --output_dir outputs \
  --camera_ids C1,C2,C3,C4,C5,C6,C7 \
  --frame_start 0 \
  --frame_end 0 \
  --detection_source annotations \
  --embedding_mode reid \
  --similarity_threshold 0.65 \
  --top_k 5
```

### Build crop dataset

```bash
python main.py build-reid-dataset \
  --dataset_path Wildtrack \
  --reid_data_dir data/reid_wildtrack \
  --train_ratio 0.7 \
  --frame_step 1 \
  --clear_reid_data
```

### Train Siamese

```bash
python main.py train-siamese \
  --reid_data_dir data/reid_wildtrack \
  --trained_weights tmp/torch/checkpoints/osnet_x1_0_wildtrack_siamese.pt \
  --max_epoch 30 \
  --batch_size 8 \
  --pairs_per_epoch 4000
```

### Train OSNet triplet/softmax

```bash
python main.py train-reid \
  --reid_data_dir data/reid_wildtrack \
  --trained_weights tmp/torch/checkpoints/osnet_x1_0_wildtrack.pt \
  --loss triplet \
  --max_epoch 30 \
  --batch_size 32
```

### Evaluate existing outputs

```bash
python scripts/evaluate.py --outputs outputs/runs/<run_id>
```

## 14. Runtime artifacts и очистка

Генерируемые директории:

```text
outputs/                 # результаты обработки
outputs/runs/            # история web-запусков
runs/reid_jobs/          # web jobs для обучения/сборки датасета
runs/reid_train/         # torchreid checkpoints
tmp/video_frames/        # временные кадры из mp4
tmp/torch/               # torch cache и checkpoints
tmp/matplotlib/          # matplotlib cache
tmp/ultralytics/         # ultralytics config/cache
data/reid_wildtrack/     # crop dataset
```

`.gitignore` исключает:

```text
__pycache__/
*.py[cod]
.DS_Store
tmp/
runtime_data/
.vendor/
outputs/
runs/
data/reid_wildtrack/
*.zip
```

Это важно, потому что веса, crop dataset, outputs и отчеты могут быть большими.

## 15. Что было исправлено в финальном ревью

1. Исправлен off-by-one в `WildtrackLoader.iter_frames`: при `frame_end=None` теперь не теряется последний кадр.
2. `ResultWriter.clear()` больше не удаляет `outputs/runs`, поэтому CLI processing не стирает историю web-запусков.
3. Исправлен stale `metrics_note`: summary больше не утверждает, что ground-truth метрики отсутствуют всегда.
4. Удален устаревший неиспользуемый `_start_match_run`.
5. Исправлен fallback выбранного output run: если выбран run из `outputs/runs/<id>`, API корректно возвращает именно этот `run_id`.
6. Исправлен подсчет pair-файлов: direct `match_pairs/*.jpg`, без учета копий `true_positive/false_positive`, чтобы счетчики не завышались.
7. Добавлен fallback чтения старых training log без sidecar JSON.
8. Убран повторный пересчет текущего кадра после batch processing.
9. В web заголовок рабочей области теперь соответствует активной вкладке.
10. Исправлен mobile overflow на узкой ширине.
11. Проверено, что вкладка обучения не отображается внутри вкладки камер.
12. `.gitignore` дополнен runtime/output артефактами.

## 16. Ограничения и риски

1. Web-сервер хранит pipeline-состояние в процессе. Это нормально для локальной работы одного пользователя, но не для одновременной работы нескольких пользователей.
2. CPU training на Mac будет медленным. Для быстрых проверок использовать малые `max_epoch`, `batch_size` и `pairs_per_epoch`.
3. `mAP` не реализован как полноценный стандартный Re-ID protocol.
4. YOLO-режим добавляет ошибку детекции к ошибке Re-ID, поэтому для честного сравнения моделей лучше использовать WILDTRACK annotations.
5. Старые архивы и копии проекта в корне оставлены нетронутыми.
6. При первом запуске OSNet может попытаться скачать pretrained weights через `gdown`. Если сети нет, нужно заранее положить checkpoint в `tmp/torch/checkpoints/`.

## 17. Рекомендованный сценарий тестирования для диплома

1. Запустить web:

```bash
python main.py web
```

2. Загрузить `Wildtrack`.
3. На вкладке обучения собрать crop dataset.
4. Запустить Siamese training:

```text
mode = Siamese пары
epochs = 30
batch = 8
pairs_per_epoch = 4000
```

5. Подключить обученные веса.
6. На вкладке камер обработать одинаковый набор кадров с разными параметрами:

```text
model A: osnet_x1_0_market1501.pt, threshold=0.65, top_k=5
model B: osnet_x1_0_wildtrack_siamese.pt, threshold=0.65, top_k=5
model C: osnet_x1_0_wildtrack_siamese.pt, threshold=0.75, top_k=5
```

7. Для каждого run открыть:

- `Обзор`;
- `Пары Re-ID`;
- `Журнал`;
- `Файлы`;
- `Отчет`.

8. В отчете использовать таблицы и графики для раздела тестирования:

- Precision/Recall/F1;
- Rank-1/Rank-5;
- TP/FP/FN;
- histogram similarity;
- histogram distance;
- processing time;
- comparison table по нескольким run.

## 18. Контрольные проверки после ревью

Рекомендуемые команды:

```bash
python -m py_compile main.py app/web.py scripts/train_reid.py scripts/train_siamese.py scripts/build_reid_dataset.py scripts/evaluate.py src/**/*.py
```

```bash
node -e "const fs=require('fs'); const html=fs.readFileSync('app/static/index.html','utf8'); const script=html.match(/<script>([\\s\\S]*)<\\/script>/)[1]; new Function(script); console.log('script syntax ok');"
```

```bash
python - <<'PY'
from src.video_input.wildtrack_loader import WildtrackLoader
loader = WildtrackLoader('Wildtrack', ['C1'])
count = sum(1 for _ in loader.iter_frames(0, None))
print(len(loader.frame_ids), count)
assert count == len(loader.frame_ids)
PY
```

Web smoke:

```bash
python main.py web
curl -s http://127.0.0.1:8000/api/reid/job-status
curl -s -I http://127.0.0.1:8000/api/report
```

Ожидаемый результат: Python/JS синтаксис проходит, loader возвращает все кадры, API отвечает JSON/HTML, web UI открывается без console errors.

