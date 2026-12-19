# YandexGPT Text Processor

HTTP API-сервис для суммаризации и извлечения ключевых пунктов из пользовательского текста через [YandexGPT](https://yandex.cloud/ru/services/yandexgpt) (OpenAI-совместимый эндпоинт).

## Архитектура

Проект разделён на четыре изолированных слоя:

```
end-to-end-llm-service/
├── api/                  # Слой HTTP API (FastAPI роуты, Pydantic-модели)
│   ├── __init__.py
│   └── routes.py         # POST /api/process, GET /api/health
├── services/             # Слой бизнес-логики
│   ├── cache.py          # In-memory кэш с TTL
│   └── processor.py      # Оркестрация: кэш → LLM → пост-обработка → кэш
├── llm/                  # Слой интеграции с LLM
│   ├── client.py         # POST-запрос к YandexGPT, обработка ошибок
│   └── __init__.py
├── config/               # Слой конфигурации
│   ├── settings.py       # Pydantic BaseSettings из .env
│   └── __init__.py
├── tests/                # Автотесты (pytest)
│   ├── test_api.py       # Интеграционные тесты через TestClient
│   ├── test_processor.py # Тесты бизнес-логики
│   ├── test_llm_client.py# Тесты LLM-клиента
│   └── test_cache.py     # Тесты кэша
├── main.py               # Точка входа (FastAPI + логирование)
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

| Слой | Назначение |
|---|---|
| **api/** | Приём HTTP-запросов, валидация Pydantic, маппинг статус-кодов |
| **services/** | Бизнес-логика: проверка кэша, вызов LLM, пост-обработка, fallback |
| **llm/** | Прямая работа с YandexGPT API через `requests` |
| **config/** | Загрузка настроек из `.env` (режим, ключи, таймауты) |

## Установка

### Требования

- Python 3.11+
- Активный ключ YandexGPT (папка `folder_id`)

### Шаги

```powershell
# 1. Клонировать репозиторий
git clone <repo-url>
cd end-to-end-llm-service

# 2. Создать виртуальное окружение
python -m venv .venv
.venv\Scripts\Activate.ps1

# 3. Установить зависимости
pip install -r requirements.txt

# 4. Настроить переменные окружения
Copy-Item .env.example .env
# Отредактируйте .env и укажите реальный LLM_API_KEY и LLM_BASE_URL
```

## Настройка .env

Скопируйте `.env.example` в `.env` и заполните значения:

| Переменная | Описание | По умолчанию |
|---|---|---|
| `APP_ENV` | Режим работы: `dev` или `prod` | `dev` |
| `LLM_API_KEY` | API-ключ YandexGPT | — (обязательно) |
| `LLM_BASE_URL` | URL OpenAI-совместимого эндпоинта | `https://yandex.net` |
| `LLM_MODEL` | Идентификатор модели | `gpt://folder_id/yandexgpt-lite/latest` |
| `LLM_TIMEOUT` | Таймаут запроса к LLM (сек) | `30` |
| `CACHE_TTL` | Время жизни кэша (сек) | `300` |

### Режимы

- **`dev`** — уровень логирования `DEBUG`, подробные сообщения
- **`prod`** — уровень логирования `INFO`, минимальный вывод

## Запуск

```powershell
uvicorn main:app --reload
```

Сервер доступен по адресу `http://localhost:8000`.

Документация Swagger UI: `http://localhost:8000/docs`

## API

### POST /api/process — обработка текста

Принимает текст и режим обработки, возвращает результат через YandexGPT с кэшированием.

**Запрос (curl):**

```bash
curl -X POST http://localhost:8000/api/process \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Python — высокоуровневый язык программирования общего назначения. Он поддерживает несколько парадигм программирования, включая объектно-ориентированное, функциональное и процедурное программирование.",
    "mode": "summary"
  }'
```

**Запрос (JSON):**

```json
{
  "text": "Python — высокоуровневый язык программирования общего назначения...",
  "mode": "summary"
}
```

**Успешный ответ (200 OK):**

```json
{
  "status": "ok",
  "result": "Python — высокоуровневый язык программирования общего назначения, поддерживающий ООП, функциональное и процедурное программирование.",
  "cached": false
}
```

При повторном идентичном запросе `"cached": true` — результат взят из кэша.

**Ошибка валидации (422 Unprocessable Entity):**

```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": ["body", "text"],
      "msg": "text must be at least 5 characters after trimming",
      "input": "abc"
    }
  ]
}
```

**Fallback / сервис недоступен (503 Service Unavailable):**

```json
{
  "status": "fallback",
  "result": "Сервис генерации временно недоступен. Попробуйте повторить запрос позже.",
  "cached": false
}
```

### GET /api/health — проверка работоспособности

```bash
curl http://localhost:8000/api/health
```

**Ответ (200 OK):**

```json
{
  "status": "ok"
}
```

## Валидация входных данных

| Поле | Ограничения |
|---|---|
| `text` | Обязательно, не пустой после `.strip()`, 5–2000 символов |
| `mode` | `"summary"` (по умолчанию) или `"key_points"` |

Некорректные данные возвращают **422** автоматически через Pydantic.

## Тесты

### Запуск всех тестов

```powershell
pytest tests/ -v
```

### Запуск конкретного файла

```powershell
pytest tests/test_api.py -v
pytest tests/test_processor.py -v
pytest tests/test_cache.py -v
pytest tests/test_llm_client.py -v
```

### Линтер

```powershell
ruff check .
```

Тесты используют моки (`unittest.mock.patch`) и не требуют реального API-ключа YandexGPT — все вызовы внешнего LLM изолированы.

## Воспроизведение fallback-ошибки

Чтобы проверить работу fallback-механизма (возврат 503 при недоступности LLM):

1. Удалите или очистите переменную `LLM_API_KEY` в `.env`:
   ```
   LLM_API_KEY=
   ```
2. Перезапустите сервер:
   ```powershell
   uvicorn main:app --reload
   ```
3. Отправьте запрос:
   ```bash
   curl -X POST http://localhost:8000/api/process \
     -H "Content-Type: application/json" \
     -d '{"text": "тест fallback ошибки", "mode": "summary"}'
   ```
4. Ожидается ответ **503** с fallback-сообщением:
   ```json
   {
     "status": "fallback",
     "result": "Сервис генерации временно недоступен. Попробуйте повторить запрос позже.",
     "cached": false
   }
   ```

## CI/CD

Пайплайн GitHub Actions настроен в `.github/workflows/ci.yml`:

- Запускается при push и pull_request в ветку `main`
- Python 3.11 и 3.12
- Линтинг: `ruff check .`
- Тесты: `pytest tests/ -v`
