# async_practical_errors.py
# Практика: устойчивые параллельные I/O-задачи с таймаутами, ретраями, отменой и лимитом параллельности
# Подходит для Python 3.11+ (используем asyncio.timeout и TaskGroup).
# Если у тебя 3.10 и ниже — заменишь asyncio.timeout -> asyncio.wait_for, TaskGroup -> create_task + gather.

import asyncio
import random
import time
from typing import Any, Dict, List, Tuple

# -------- Настройки (как в проде можно вынести в конфиг) --------
MAX_CONCURRENCY = 5           # сколько задач одновременно
PER_TASK_TIMEOUT = 2.5        # таймаут на одну попытку (сек)
MAX_RETRIES = 3               # сколько раз перезапускать при временных сбоях
BASE_BACKOFF = 0.2            # базовая пауза между ретраями (экспоненциальная + джиттер)
OVERALL_TIMEOUT = 10          # общий лимит времени на всё (сек)

# Классы ошибок — разделяем "временные" (перезапускаемые) и "фатальные"
class TemporaryError(Exception):
    """Временный сбой (сеть, 5xx, rate limit) — пробуем ретрай."""
    pass

class FatalError(Exception):
    """Фатальный сбой — дальше нет смысла пытаться."""
    pass

# -------- Условный "внешний вызов" (эмуляция API) --------
async def fake_api_call(item_id: int) -> Dict[str, Any]:
    """
    Эмулируем:
    - задержку сети,
    - случайные временные ошибки,
    - редкие фатальные ошибки.
    """
    # Неблокирующая задержка I/O (важно: asyncio.sleep, не time.sleep)
    await asyncio.sleep(random.uniform(0.05, 0.8))

    r = random.random()
    if r < 0.10:
        raise FatalError(f"Item {item_id}: fatal validation error")
    elif r < 0.30:
        raise TemporaryError(f"Item {item_id}: 503 Service Unavailable")
    else:
        return {"id": item_id, "value": f"ok-{item_id}"}

# -------- Ретрай с экспоненциальным бэкоффом + джиттером --------
async def call_with_retries(item_id: int) -> Dict[str, Any]:
    """
    Одна "надёжная" операция:
    - таймаут на попытку;
    - ретраи при TemporaryError;
    - прекращаем сразу при FatalError;
    - возвращаем результат или пробрасываем последнюю ошибку.
    """
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            # Таймаут на конкретную попытку
            async with asyncio.timeout(PER_TASK_TIMEOUT):
                return await fake_api_call(item_id)

        except FatalError as e:
            # Фатальная — не ретраим, сразу пробрасываем
            raise e

        except TemporaryError as e:
            # Временный сбой: если есть ещё попытки — ждём по экспоненте
            if attempt < MAX_RETRIES:
                # Экспонента + небольшой джиттер, чтобы разгрузить пики
                backoff = BASE_BACKOFF * (2 ** (attempt - 1))
                backoff += random.uniform(0, BASE_BACKOFF)
                print(f"[{item_id}] TemporaryError: {e}. Retry in {backoff:.2f}s (attempt {attempt}/{MAX_RETRIES})")
                await asyncio.sleep(backoff)
            else:
                # Попытки закончились — пробрасываем
                raise e

        except asyncio.TimeoutError:
            # Истек таймаут попытки — считаем временной ошибкой
            if attempt < MAX_RETRIES:
                backoff = BASE_BACKOFF * (2 ** (attempt - 1))
                backoff += random.uniform(0, BASE_BACKOFF)
                print(f"[{item_id}] Attempt timed out. Retry in {backoff:.2f}s (attempt {attempt}/{MAX_RETRIES})")
                await asyncio.sleep(backoff)
            else:
                raise TemporaryError(f"Item {item_id}: timed out after {MAX_RETRIES} attempts")

# -------- Обёртка под семафор (лимит параллельности) --------
async def bounded_call(semaphore: asyncio.Semaphore, item_id: int) -> Tuple[int, Dict[str, Any] | Exception]:
    """
    Гарантируем, что одновременно выполняется не больше MAX_CONCURRENCY задач.
    Возвращаем (id, результат/ошибка) — то есть НЕ бросаем, а даём вызывающему сам решить политику.
    """
    async with semaphore:
        try:
            result = await call_with_retries(item_id)
            return (item_id, result)
        except Exception as e:
            return (item_id, e)

# -------- Высокоуровневая координация задач --------
async def process_all(items: List[int]) -> Dict[str, Any]:
    """
    - Запуск всех задач с ограничением параллельности;
    - Общий таймаут на всё;
    - Политика обработки ошибок:
        * Если прилетает FatalError — отменяем всё остальное (fail-fast).
        * TemporaryError и timeout после всех ретраев — считаем "частичной неудачей", но не падаем всем пайплайном.
    - Собираем результаты и ошибки отдельно.
    """
    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
    results: Dict[int, Dict[str, Any]] = {}
    errors: Dict[int, Exception] = {}

    start = time.perf_counter()

    try:
        async with asyncio.timeout(OVERALL_TIMEOUT):
            # Структурированная конкуррентность: TaskGroup удобна для массового запуска
            async with asyncio.TaskGroup() as tg:
                tasks = {}
                for item in items:
                    tasks[item] = tg.create_task(bounded_call(semaphore, item))

                # Собираем результаты по мере завершения TaskGroup (в порядке запуска)
                for item_id, task in tasks.items():
                    try:
                        idx, payload = await task
                        if isinstance(payload, Exception):
                            # Политика: фатальные — прерываем всё
                            if isinstance(payload, FatalError):
                                raise payload
                            # Временные/прочие — фиксируем, но продолжаем
                            errors[idx] = payload
                        else:
                            results[idx] = payload
                    except Exception as e:
                        # Если сюда долетела фатальная — TaskGroup автоматически отменит остальные задачи
                        raise e

    except FatalError as e:
        # Fail-fast: прервали всё из-за фатальной ошибки
        return {
            "ok": results,
            "errors": errors | {"__fatal__": e},
            "elapsed": round(time.perf_counter() - start, 3),
            "status": "aborted_on_fatal"
        }
    except asyncio.TimeoutError:
        # Общий таймаут: отмена всех задач TaskGroup произошла автоматически
        return {
            "ok": results,
            "errors": errors | {"__overall_timeout__": asyncio.TimeoutError(f"overall>{OVERALL_TIMEOUT}s")},
            "elapsed": round(time.perf_counter() - start, 3),
            "status": "aborted_on_overall_timeout"
        }

    # Успешно (частично или полностью)
    return {
        "ok": results,
        "errors": errors,
        "elapsed": round(time.perf_counter() - start, 3),
        "status": "ok_partial" if errors else "ok_full"
    }

# -------- Точка входа --------
async def main():
    # Набор «элементов», которые надо обработать параллельно
    items = list(range(1, 26))

    summary = await process_all(items)

    # Итоговый отчёт (в проде — логируй структурировано)
    print("\n=== SUMMARY ===")
    print("Status:", summary["status"])
    print("Elapsed:", summary["elapsed"], "s")
    print("Success:", len(summary["ok"]))
    print("Errors :", len(summary["errors"]))
    if summary["errors"]:
        print("Errors detail (first 5):")
        for k, v in list(summary["errors"].items())[:5]:
            print(" ", k, "->", repr(v))

if __name__ == "__main__":
    asyncio.run(main())
