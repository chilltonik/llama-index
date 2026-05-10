from enum import Enum, auto
from dataclasses import dataclass

# ---------- Общие примитивы ----------
class State(Enum):
    IDLE = auto()
    PLAN = auto()
    ACT = auto()
    VALIDATE = auto()
    DONE = auto()
    FAIL = auto()

@dataclass
class Context:
    query: str
    docs: list | None = None
    result: str | None = None
    error: str | None = None

# ---------- Агент 1: Retriever c жёсткой FSM ----------
class RetrieverFSM:
    def __init__(self):
        self.state = State.IDLE

    # Guards
    def _can_plan(self, ctx: Context) -> bool:
        return bool(ctx.query and ctx.query.strip())

    def _act_success(self, ctx: Context) -> bool:
        return bool(ctx.docs)

    def _is_valid(self, ctx: Context) -> bool:
        return len(ctx.docs or []) > 0

    # Actions
    def _do_plan(self, ctx: Context):
        # здесь можно парсить запрос, выбирать индекс и т.п.
        pass

    def _do_act(self, ctx: Context, vector_store):
        try:
            hits = vector_store.search(ctx.query, top_k=5)  # замените на реальный вызов
            ctx.docs = hits
        except Exception as e:
            ctx.error = str(e)

    def _do_validate(self, ctx: Context):
        if ctx.docs:
            ctx.docs = [d for d in ctx.docs if d]  # простая фильтрация

    def run(self, ctx: Context, vector_store):
        # итеративный прогон по таблице переходов
        self.state = State.IDLE
        while self.state not in (State.DONE, State.FAIL):
            if self.state == State.IDLE:
                self.state = State.PLAN if self._can_plan(ctx) else State.FAIL
            elif self.state == State.PLAN:
                self._do_plan(ctx)
                self._do_act(ctx, vector_store)
                self.state = State.ACT
            elif self.state == State.ACT:
                self.state = State.VALIDATE if self._act_success(ctx) else State.FAIL
            elif self.state == State.VALIDATE:
                self._do_validate(ctx)
                self.state = State.DONE if self._is_valid(ctx) else State.FAIL
        return ctx

# ---------- Агент 2: Summarizer c жёсткой FSM ----------
class SummarizerFSM:
    def __init__(self):
        self.state = State.IDLE

    # Guards
    def _has_content(self, ctx: Context) -> bool:
        return bool((ctx.docs and len(ctx.docs) > 0) or ctx.result)

    def _is_summary_ok(self, ctx: Context) -> bool:
        return bool(ctx.result and len(ctx.result) >= 20)  # грубая проверка

    # Actions
    def _do_plan(self, ctx: Context):
        pass  # можно выбрать стратегию сжатия

    def _do_act(self, ctx: Context, llm):
        # В реале: llm("Суммаризуй эти документы ...")
        content = "\n".join(map(str, ctx.docs or [])) if ctx.docs else (ctx.result or "")
        ctx.result = llm.summarize(content)  # подставьте вызов вашего LLM (Ollama/OpenAI)

    def _do_validate(self, ctx: Context):
        # минимальная чистка, проверка пустот
        if ctx.result:
            ctx.result = ctx.result.strip()

    def run(self, ctx: Context, llm):
        self.state = State.IDLE
        while self.state not in (State.DONE, State.FAIL):
            if self.state == State.IDLE:
                self.state = State.PLAN if self._has_content(ctx) else State.FAIL
            elif self.state == State.PLAN:
                self._do_plan(ctx)
                self._do_act(ctx, llm)
                self.state = State.ACT
            elif self.state == State.ACT:
                self._do_validate(ctx)
                self.state = State.DONE if self._is_summary_ok(ctx) else State.FAIL
        return ctx

# ---------- Жёсткий Router (правила) ----------
class RuleRouter:
    def __init__(self, retriever: RetrieverFSM, summarizer: SummarizerFSM, vector_store, llm):
        self.retriever = retriever
        self.summarizer = summarizer
        self.vector_store = vector_store
        self.llm = llm

    def route(self, query: str) -> str:
        ctx = Context(query=query)

        # Простейшие правила (пример):
        q = query.lower()
        # 1) если нужно "найти/поискать" → сначала Retrieval, потом Summary
        if any(k in q for k in ["find", "search", "retrieve", "искать", "найди", "поиск"]):
            ctx = self.retriever.run(ctx, self.vector_store)
            if ctx.error or not ctx.docs:
                return f"[Retrieval FAIL] {ctx.error or 'no docs'}"
            ctx = self.summarizer.run(ctx, self.llm)
            return ctx.result if self.retriever.state == State.DONE else "[Summarization FAIL]"

        # 2) если нужно "суммаризировать текст" без поиска → сразу Summarizer
        if any(k in q for k in ["summarize", "summary", "суммариз", "кратко"]):
            # предполагаем, что текст в query или добавлен в ctx.result извне
            ctx.result = query  # или вынесите текст в ctx.docs/result до вызова
            ctx = self.summarizer.run(ctx, self.llm)
            return ctx.result if self.summarizer.state == State.DONE else "[Summarization FAIL]"

        # 3) дефолт: пробуем Retrieval → Summarizer
        ctx = self.retriever.run(ctx, self.vector_store)
        if ctx.error or not ctx.docs:
            return f"[Default Retrieval FAIL] {ctx.error or 'no docs'}"
        ctx = self.summarizer.run(ctx, self.llm)
        return ctx.result if self.retriever.state == State.DONE else "[Default Summarization FAIL]"

# ---------- Пример интеграции ----------
# Подставьте ваши реализации
class DummyVectorStore:
    def search(self, q, top_k=5):
        return [f"Doc about {q} #{i}" for i in range(1, top_k+1)]

class DummyLLM:
    def summarize(self, text: str) -> str:
        return f"Summary: {text[:200]}..."

# Wiring
router = RuleRouter(
    retriever=RetrieverFSM(),
    summarizer=SummarizerFSM(),
    vector_store=DummyVectorStore(),
    llm=DummyLLM()
)

# Пробный вызов:
print(router.route("Найди факты про reinforcement learning и кратко суммаризуй"))
