# async_summary.py
# Резюме по асинхронности в Python (по нашим шагам и твоим уточнениям)

import asyncio
import time

# -----------------------------
# 0) Корутины: создать ≠ выполнить
# -----------------------------
async def hello():
    # Это асинхронная функция. Пока не "ожидаемая", она не выполняется.
    await asyncio.sleep(0.1)
    return "hello"

def demo_coroutine_creation():
    # Вызов async-функции возвращает КОРУТИНУ (объект-план), а не запускает её сразу
    coro = hello()
    print("Тип:", type(coro))  # <class 'coroutine'>
    # Если просто сделать hello() без asyncio.run/await — ничего не выполнится.


# -----------------------------
# 1) Event loop и asyncio.run
# -----------------------------
async def demo_run():
    # asyncio.run(...) создаёт event loop, запускает корутину и закрывает loop
    msg = await hello()
    print("demo_run:", msg)


# -----------------------------
# 2) await — «вежливое ожидание»: приостанавливает ТЕКУЩУЮ корутину,
# отдавая управление event loop'у другим задачам (твой важный тезис!)
# -----------------------------
async def awaited_sleep(tag, delay):
    print(f"{tag}: start")
    await asyncio.sleep(delay)  # не блокирует поток; loop может переключать задачи
    print(f"{tag}: end")

async def demo_sequential_vs_concurrent():
    print("\n== Последовательно (await по очереди) ==")
    await awaited_sleep("A", 1)   # ждём завершения A
    await awaited_sleep("B", 1)   # затем ждём B
    # Итог ≈ 2 секунды

    print("\n== Параллельно (через create_task + gather) ==")
    t1 = asyncio.create_task(awaited_sleep("C", 1))
    t2 = asyncio.create_task(awaited_sleep("D", 1))
    await asyncio.gather(t1, t2)  # ждём их ОДНОВРЕМЕННО
    # Итог ≈ 1 секунда (за счёт перекрытия ожиданий)


# -----------------------------
# 3) create_task vs await: важные нюансы
# -----------------------------
async def double(x):
    await asyncio.sleep(0.5)
    return x * 2

async def demo_tasks_and_gather():
    # ПАРАЛЛЕЛЬНЫЙ запуск
    t1 = asyncio.create_task(double(3))
    t2 = asyncio.create_task(double(5))

    # ⚠ Если сделать так: r1 = await t1; r2 = await t2 — ожидание станет ПОСЛЕДОВАТЕЛЬНЫМ
    # Поэтому правильно так:
    r1, r2 = await asyncio.gather(t1, t2)
    print("gather results:", r1, r2)  # 6 10

    # ВАЖНО: await asyncio.create_task(double(7)) — по сути, «запустил и сразу дождался» (последовательно)
    r3 = await asyncio.create_task(double(7))
    print("await(create_task(...)):", r3)

    # Ещё нюанс: создать задачу и НЕ ждать её — риск, что она не успеет завершиться,
    # если event loop закроется раньше.
    asyncio.create_task(double(9))  # без await — может не завершиться (зависит от жизненного цикла loop)


# -----------------------------
# 4) Почему time.sleep «ломает» асинхронность (блокирует поток и GIL)
# -----------------------------
async def uses_time_sleep_bad():
    print("bad: start")
    time.sleep(1)  # ❌ БЛОКИРУЕТ весь поток -> loop НЕ может переключаться
    print("bad: end")

async def uses_asyncio_sleep_good():
    print("good: start")
    await asyncio.sleep(1)  # ✅ НЕ блокирует, даёт loop'у переключать задачи
    print("good: end")

async def demo_blocking_vs_nonblocking():
    print("\n== Плохо: time.sleep (блокирует) ==")
    # Запустим две корутины "параллельно", но одна из них вызывает time.sleep
    t1 = asyncio.create_task(uses_time_sleep_bad())
    t2 = asyncio.create_task(uses_asyncio_sleep_good())
    # Из-за time.sleep(1) всё будет ждать блокирующую паузу
    await asyncio.gather(t1, t2)

    print("\n== Хорошо: оба на asyncio.sleep ==")
    t3 = asyncio.create_task(uses_asyncio_sleep_good())
    t4 = asyncio.create_task(uses_asyncio_sleep_good())
    await asyncio.gather(t3, t4)  # реально параллельно по ожиданиям


# -----------------------------
# 5) Возврат значений и обработка ошибок
# -----------------------------
async def might_fail(x):
    await asyncio.sleep(0.2)
    if x % 2 == 0:
        raise ValueError(f"boom on {x}")
    return x

async def demo_results_and_errors():
    tasks = [asyncio.create_task(might_fail(i)) for i in range(4)]
    try:
        # По умолчанию, если любая задача упадёт — gather бросит исключение и отменит остальные.
        results = await asyncio.gather(*tasks)
        print("results:", results)
    except Exception as e:
        print("gather raised:", repr(e))

    # Если нам нужно собрать ВСЕ результаты (включая ошибки), используем return_exceptions=True
    tasks = [asyncio.create_task(might_fail(i)) for i in range(4)]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    print("results with exceptions:")
    for i, r in enumerate(results):
        if isinstance(r, Exception):
            print(f"  {i}: ERROR -> {r!r}")
        else:
            print(f"  {i}: OK -> {r}")


# -----------------------------
# 6) CPU-bound задачи: асинхронность не ускорит чистый CPU
#    (для CPU — multiprocessing / ThreadPool/ProcessPool executors)
# -----------------------------
def cpu_heavy(n: int) -> int:
    # Имитируем тяжёлый CPU-расчёт
    s = 0
    for i in range(10_000_00):
        s += (i * n) % 97
    return s

async def demo_cpu_note():
    # await тут бесполезен — это синхронная CPU-функция.
    # Асинхронность помогает перекрывать ОЖИДАНИЯ (IO, sleep), а не ускоряет чистый CPU.
    # Для CPU-задач нужны другие инструменты: ProcessPoolExecutor и т.п.
    print("\nCPU-bound задачи не ускоряются async-ом (нужны процессы/пулы).")


# -----------------------------
# Запуск всех демонстраций
# -----------------------------
async def main():
    demo_coroutine_creation()
    await demo_run()
    await demo_sequential_vs_concurrent()
    await demo_tasks_and_gather()
    await demo_blocking_vs_nonblocking()
    await demo_results_and_errors()
    await demo_cpu_note()
    print("\nГотово.")

if __name__ == "__main__":
    asyncio.run(main())
