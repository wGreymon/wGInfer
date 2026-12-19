from __future__ import annotations

import asyncio
import queue
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Deque, Dict, Iterator, List, Optional, Sequence, Set

from .._wginfer.models import Qwen2BatchItem


@dataclass(frozen=True)
class SamplingParams:
    max_new_tokens: int = 128
    top_k: int = 1
    top_p: float = 1.0
    temperature: float = 1.0
    ignore_eos: bool = False
    stop_token_ids: Optional[Sequence[int]] = None

    def normalized(self) -> "SamplingParams":
        max_new = max(1, int(self.max_new_tokens))
        top_k = max(0, int(self.top_k))
        top_p = float(self.top_p)
        temp = float(self.temperature)
        if temp <= 0.0:
            top_k, top_p, temp = 1, 1.0, 1.0
        stops = tuple(int(x) for x in self.stop_token_ids) if self.stop_token_ids else None
        return SamplingParams(
            max_new_tokens=max_new,
            top_k=top_k,
            top_p=top_p,
            temperature=temp,
            ignore_eos=bool(self.ignore_eos),
            stop_token_ids=stops,
        )


@dataclass(frozen=True)
class EngineConfig:
    max_batch_size: int = 32
    max_num_batched_tokens: int = 1024
    chunked_prefill_size: int = 512
    enable_chunked_prefill: bool = True
    kv_headroom_pages: int = 2


@dataclass(frozen=True)
class TokenOutput:
    token_id: Optional[int]
    finish_reason: Optional[str]
    prompt_tokens: int
    completion_tokens: int
    error: Optional[str] = None


@dataclass(frozen=True)
class GenerationResult:
    request_id: str
    prompt_ids: List[int]
    generated_ids: List[int]
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    ttft_s: float
    total_time_s: float
    preempt_count: int


class RequestHandle:
    """Thread-safe sync & async handle for a request managed by ContinuousBatchingEngine."""

    def __init__(self, engine: "ContinuousBatchingEngine", request_id: str, prompt_ids: List[int]):
        self._engine = engine
        self.request_id = request_id
        self._prompt_ids = list(prompt_ids)
        self._lock = threading.Lock()
        self._sync_queue: "queue.Queue[TokenOutput]" = queue.Queue()
        self._async_loop: Optional[asyncio.AbstractEventLoop] = None
        self._async_queue: Optional["asyncio.Queue[TokenOutput]"] = None
        self._done = False
        self._cancelled = False
        self._generated_ids: List[int] = []
        self._finish_reason: str = "stop"
        self._error: Optional[str] = None
        self._ttft_s: float = 0.0
        self._total_time_s: float = 0.0
        self._preempt_count: int = 0
        self._done_event = threading.Event()
        self._history: List[TokenOutput] = []

    def _emit(
        self,
        item: TokenOutput,
        *,
        is_terminal: bool = False,
        ttft_s: Optional[float] = None,
        total_time_s: Optional[float] = None,
        preempt_count: Optional[int] = None,
    ) -> None:
        with self._lock:
            if self._done:
                return
            if item.token_id is not None:
                self._generated_ids.append(int(item.token_id))
            if ttft_s is not None and self._ttft_s == 0.0:
                self._ttft_s = ttft_s
            if preempt_count is not None:
                self._preempt_count = preempt_count
            if is_terminal:
                self._done = True
                if total_time_s is not None:
                    self._total_time_s = total_time_s
                if item.finish_reason is not None:
                    self._finish_reason = item.finish_reason
                if item.error is not None:
                    self._error = item.error
            self._history.append(item)
            self._sync_queue.put(item)
            loop = self._async_loop
            aqueue = self._async_queue
            if loop is not None and aqueue is not None:
                try:
                    loop.call_soon_threadsafe(aqueue.put_nowait, item)
                except RuntimeError:
                    pass
            if is_terminal:
                self._done_event.set()

    def _fail(self, message: str, total_time_s: float, preempt_count: int) -> None:
        with self._lock:
            prompt_len = len(self._prompt_ids)
            comp_len = len(self._generated_ids)
        self._emit(
            TokenOutput(
                token_id=None,
                finish_reason="error",
                prompt_tokens=prompt_len,
                completion_tokens=comp_len,
                error=message,
            ),
            is_terminal=True,
            total_time_s=total_time_s,
            preempt_count=preempt_count,
        )

    def _mark_cancelled(self) -> bool:
        with self._lock:
            if self._done or self._cancelled:
                return False
            self._cancelled = True
            return True

    def is_cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    def is_done(self) -> bool:
        with self._lock:
            return self._done

    def cancel(self) -> None:
        if self._mark_cancelled():
            self._engine._cancel_request(self.request_id)

    def __iter__(self) -> Iterator[TokenOutput]:
        while True:
            item = self._sync_queue.get()
            if item.error is not None:
                raise RuntimeError(item.error)
            yield item
            if item.finish_reason is not None:
                return

    async def aiter(self) -> AsyncIterator[TokenOutput]:
        loop = asyncio.get_running_loop()
        aqueue: "asyncio.Queue[TokenOutput]" = asyncio.Queue()
        with self._lock:
            for prev in self._history:
                aqueue.put_nowait(prev)
            self._async_loop = loop
            self._async_queue = aqueue
        try:
            while True:
                item = await aqueue.get()
                if item.error is not None:
                    raise RuntimeError(item.error)
                yield item
                if item.finish_reason is not None:
                    return
        finally:
            with self._lock:
                if self._async_queue is aqueue:
                    self._async_loop = None
                    self._async_queue = None

    def result(self, timeout: Optional[float] = None) -> GenerationResult:
        if not self._done_event.wait(timeout=timeout):
            raise TimeoutError(f"Timed out waiting for request {self.request_id}")
        return self._build_result()

    async def aresult(self) -> GenerationResult:
        async for _ in self.aiter():
            pass
        return self._build_result()

    def _build_result(self) -> GenerationResult:
        with self._lock:
            if self._error is not None:
                raise RuntimeError(self._error)
            return GenerationResult(
                request_id=self.request_id,
                prompt_ids=list(self._prompt_ids),
                generated_ids=list(self._generated_ids),
                finish_reason=self._finish_reason,
                prompt_tokens=len(self._prompt_ids),
                completion_tokens=len(self._generated_ids),
                ttft_s=self._ttft_s,
                total_time_s=self._total_time_s,
                preempt_count=self._preempt_count,
            )


@dataclass
class _SequenceState:
    request_id: str
    seq_order: int
    prompt_ids: List[int]
    params: SamplingParams
    handle: RequestHandle
    stop_tokens: Set[int]
    submitted_at: float
    generated_ids: List[int] = field(default_factory=list)
    prefill_offset: int = 0
    kv_request: Any = None
    first_token_at: Optional[float] = None
    preempt_count: int = 0

    def full_len(self) -> int:
        return len(self.prompt_ids) + len(self.generated_ids)

    def remaining_tokens(self) -> int:
        return self.full_len() - self.prefill_offset

    def slice_tokens(self, chunk: int) -> List[int]:
        start = self.prefill_offset
        end = start + chunk
        prompt_len = len(self.prompt_ids)
        if end <= prompt_len:
            return self.prompt_ids[start:end]
        if start >= prompt_len:
            return self.generated_ids[start - prompt_len : end - prompt_len]
        return self.prompt_ids[start:] + self.generated_ids[: end - prompt_len]

    def release_kv(self) -> None:
        if self.kv_request is not None:
            self.kv_request.reset_cache()
            self.kv_request = None


def _pages_for_tokens(tokens: int, page_size: int) -> int:
    if page_size <= 0 or tokens <= 0:
        return 0
    return (tokens + page_size - 1) // page_size


def _extra_pages_needed(seq: _SequenceState, chunk: int, page_size: int) -> int:
    if page_size <= 0:
        return 0
    held = _pages_for_tokens(seq.prefill_offset, page_size) if seq.kv_request is not None else 0
    needed = _pages_for_tokens(seq.prefill_offset + chunk, page_size)
    return max(0, needed - held)


class ContinuousBatchingEngine:
    """Iteration-level continuous batching scheduler with chunked prefill and LIFO preemption."""

    def __init__(self, model: Any, config: Optional[EngineConfig] = None):
        self.model = model
        self.config = config or EngineConfig()
        if self.config.max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive")
        if self.config.max_num_batched_tokens <= 0:
            raise ValueError("max_num_batched_tokens must be positive")
        if self.config.chunked_prefill_size <= 0:
            raise ValueError("chunked_prefill_size must be positive")

        self._cond = threading.Condition()
        self._waiting: Deque[_SequenceState] = deque()
        self._running_decode: List[_SequenceState] = []
        self._running_prefill: List[_SequenceState] = []
        self._cancelled_ids: Set[str] = set()
        self._next_seq_order = 0
        self._stop_flag = False
        self._thread: Optional[threading.Thread] = None

        self._total_steps = 0
        self._total_preemptions = 0
        self._peak_batch_size = 0
        self._total_batched_tokens = 0

    def start(self) -> None:
        with self._cond:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_flag = False
            self._thread = threading.Thread(
                target=self._run_loop, name="wginfer-cb-scheduler", daemon=True
            )
            self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        with self._cond:
            self._stop_flag = True
            self._cond.notify_all()
            thread = self._thread
        if thread is not None:
            thread.join(timeout=timeout)
        with self._cond:
            self._thread = None
            for seq in list(self._waiting) + self._running_decode + self._running_prefill:
                seq.release_kv()
                if not seq.handle.is_done():
                    seq.handle._fail(
                        "Engine stopped before request completed",
                        time.perf_counter() - seq.submitted_at,
                        seq.preempt_count,
                    )
            self._waiting.clear()
            self._running_decode.clear()
            self._running_prefill.clear()

    def __enter__(self) -> "ContinuousBatchingEngine":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def submit(self, prompt_ids: Sequence[int], params: Optional[SamplingParams] = None) -> RequestHandle:
        prompt = [int(x) for x in prompt_ids]
        if not prompt:
            raise ValueError("prompt_ids must not be empty")
        norm_params = (params or SamplingParams()).normalized()
        req_id = f"req-{uuid.uuid4().hex[:16]}"
        handle = RequestHandle(self, req_id, prompt)

        stop_tokens: Set[int] = set(norm_params.stop_token_ids or ())
        end_token = getattr(getattr(self.model, "meta", None), "end_token", None)
        if not norm_params.ignore_eos and end_token is not None:
            stop_tokens.add(int(end_token))

        maxseq = int(getattr(getattr(self.model, "meta", None), "maxseq", 0))
        if maxseq > 0 and len(prompt) >= maxseq:
            handle._fail(
                f"prompt length {len(prompt)} exceeds model maxseq {maxseq}",
                0.0,
                0,
            )
            return handle

        with self._cond:
            if self._stop_flag:
                raise RuntimeError("ContinuousBatchingEngine is stopped")
            self._next_seq_order += 1
            seq = _SequenceState(
                request_id=req_id,
                seq_order=self._next_seq_order,
                prompt_ids=prompt,
                params=norm_params,
                handle=handle,
                stop_tokens=stop_tokens,
                submitted_at=time.perf_counter(),
            )
            self._waiting.append(seq)
            self._cond.notify()
        return handle

    def _cancel_request(self, request_id: str) -> None:
        with self._cond:
            self._cancelled_ids.add(request_id)
            self._cond.notify()

    def generate_batch(
        self,
        prompts: Sequence[Sequence[int]],
        sampling_params: Optional[Sequence[SamplingParams]] = None,
    ) -> List[GenerationResult]:
        if sampling_params is not None and len(sampling_params) != len(prompts):
            raise ValueError("sampling_params length must match prompts length")
        handles = [
            self.submit(p, sampling_params[i] if sampling_params is not None else None)
            for i, p in enumerate(prompts)
        ]
        return [h.result() for h in handles]

    def stats(self) -> Dict[str, Any]:
        pool_stats = self.model.model.kv_pool_stats() if hasattr(self.model, "model") else {}
        with self._cond:
            return {
                "waiting": len(self._waiting),
                "running": len(self._running_decode) + len(self._running_prefill),
                "running_decode": len(self._running_decode),
                "running_prefill": len(self._running_prefill),
                "total_steps": self._total_steps,
                "total_preemptions": self._total_preemptions,
                "peak_batch_size": self._peak_batch_size,
                "total_batched_tokens": self._total_batched_tokens,
                "kv_pool": pool_stats,
            }

    def _pool_info(self) -> tuple[int, int, int]:
        pool_stats = self.model.model.kv_pool_stats() if hasattr(self.model, "model") else {}
        page_size = int(pool_stats.get("page_size", 0))
        total_pages = int(pool_stats.get("total_pages", 0))
        free_pages = int(pool_stats.get("free_pages", 0))
        return page_size, total_pages, free_pages

    def _reclaim_cancelled(self) -> None:
        with self._cond:
            if not self._cancelled_ids:
                return
            cancelled = self._cancelled_ids
            self._cancelled_ids = set()

            kept_waiting: Deque[_SequenceState] = deque()
            for seq in self._waiting:
                if seq.request_id in cancelled or seq.handle.is_cancelled():
                    seq.release_kv()
                    self._emit_cancelled(seq)
                else:
                    kept_waiting.append(seq)
            self._waiting = kept_waiting

            kept_decode: List[_SequenceState] = []
            for seq in self._running_decode:
                if seq.request_id in cancelled or seq.handle.is_cancelled():
                    seq.release_kv()
                    self._emit_cancelled(seq)
                else:
                    kept_decode.append(seq)
            self._running_decode = kept_decode

            kept_prefill: List[_SequenceState] = []
            for seq in self._running_prefill:
                if seq.request_id in cancelled or seq.handle.is_cancelled():
                    seq.release_kv()
                    self._emit_cancelled(seq)
                else:
                    kept_prefill.append(seq)
            self._running_prefill = kept_prefill

    def _emit_cancelled(self, seq: _SequenceState) -> None:
        seq.handle._emit(
            TokenOutput(
                token_id=None,
                finish_reason="cancelled",
                prompt_tokens=len(seq.prompt_ids),
                completion_tokens=len(seq.generated_ids),
            ),
            is_terminal=True,
            total_time_s=time.perf_counter() - seq.submitted_at,
            preempt_count=seq.preempt_count,
        )

    def _preempt_seq(self, seq: _SequenceState) -> None:
        seq.release_kv()
        seq.prefill_offset = 0
        seq.preempt_count += 1
        with self._cond:
            self._total_preemptions += 1
            self._waiting.appendleft(seq)

    def _run_loop(self) -> None:
        while True:
            self._reclaim_cancelled()
            with self._cond:
                while (
                    not self._stop_flag
                    and not self._waiting
                    and not self._running_decode
                    and not self._running_prefill
                ):
                    self._cond.wait()
                if self._stop_flag:
                    return
            self._reclaim_cancelled()
            if not (self._waiting or self._running_decode or self._running_prefill):
                continue
            self._schedule_and_step()

    def _schedule_and_step(self) -> None:
        page_size, total_pages, free_pages = self._pool_info()
        paged = page_size > 0 and total_pages > 0
        max_batch = self.config.max_batch_size
        max_tokens = self.config.max_num_batched_tokens
        chunk_limit = self.config.chunked_prefill_size if self.config.enable_chunked_prefill else max_tokens

        # 1. Ensure running decode requests fit in KV pool (LIFO preemption if exhausted).
        if paged:
            while self._running_decode:
                decode_need = sum(_extra_pages_needed(s, 1, page_size) for s in self._running_decode)
                if free_pages >= decode_need:
                    break
                if self._running_prefill:
                    # Drop the newest in-flight chunked prefill before evicting decoding requests.
                    self._running_prefill.sort(key=lambda s: s.seq_order)
                    victim = self._running_prefill.pop()
                    self._preempt_seq(victim)
                    _, _, free_pages = self._pool_info()
                    continue
                if len(self._running_decode) > 1:
                    self._running_decode.sort(key=lambda s: s.seq_order)
                    victim = self._running_decode.pop()
                    self._preempt_seq(victim)
                    _, _, free_pages = self._pool_info()
                    continue
                # Single decode sequence alone exceeds pool capacity.
                lone = self._running_decode.pop()
                lone.release_kv()
                lone.handle._fail(
                    "KV page pool exhausted by single request",
                    time.perf_counter() - lone.submitted_at,
                    lone.preempt_count,
                )
                return

        scheduled: List[tuple[_SequenceState, int, bool]] = []  # (seq, chunk_len, compute_logits)
        reserved_pages = 0

        # Schedule running decode requests first (priority for low ITL).
        if len(self._running_decode) > max_batch:
            self._running_decode.sort(key=lambda s: s.seq_order)
            while len(self._running_decode) > max_batch:
                victim = self._running_decode.pop()
                self._preempt_seq(victim)

        decode_count = len(self._running_decode)
        token_budget = max_tokens - decode_count
        if token_budget < 0:
            self._running_decode.sort(key=lambda s: s.seq_order)
            while len(self._running_decode) > max_tokens:
                victim = self._running_decode.pop()
                self._preempt_seq(victim)
            decode_count = len(self._running_decode)
            token_budget = max_tokens - decode_count

        for seq in self._running_decode:
            scheduled.append((seq, 1, True))
            if paged:
                reserved_pages += _extra_pages_needed(seq, 1, page_size)

        # 2. Continue active chunked prefills within token and KV budget.
        headroom = (
            self.config.kv_headroom_pages
            if (paged and decode_count > 0 and total_pages > self.config.kv_headroom_pages)
            else 0
        )
        remaining_prefill: List[_SequenceState] = []
        for seq in self._running_prefill:
            if len(scheduled) >= max_batch or token_budget <= 0:
                remaining_prefill.append(seq)
                continue
            rem = seq.remaining_tokens()
            chunk = min(rem, chunk_limit, token_budget)
            if paged:
                need = _extra_pages_needed(seq, chunk, page_size)
                if free_pages - reserved_pages < need + headroom:
                    if decode_count == 0 and len(scheduled) == 0 and _pages_for_tokens(seq.prefill_offset + chunk, page_size) > total_pages:
                        seq.release_kv()
                        seq.handle._fail(
                            "KV page pool too small for request prefill chunk",
                            time.perf_counter() - seq.submitted_at,
                            seq.preempt_count,
                        )
                        continue
                    remaining_prefill.append(seq)
                    continue
                reserved_pages += need
            is_last = (seq.prefill_offset + chunk == seq.full_len())
            scheduled.append((seq, chunk, is_last))
            token_budget -= chunk
        self._running_prefill = remaining_prefill

        # 3. Admit new waiting requests (FCFS).
        while len(scheduled) < max_batch and token_budget > 0:
            with self._cond:
                if not self._waiting:
                    break
                seq = self._waiting[0]
            if seq.handle.is_cancelled():
                with self._cond:
                    if self._waiting and self._waiting[0] is seq:
                        self._waiting.popleft()
                seq.release_kv()
                self._emit_cancelled(seq)
                continue

            rem = seq.remaining_tokens()
            chunk = min(rem, chunk_limit, token_budget)
            if paged:
                total_needed_for_chunk = _pages_for_tokens(seq.prefill_offset + chunk, page_size)
                if total_needed_for_chunk > total_pages:
                    with self._cond:
                        if self._waiting and self._waiting[0] is seq:
                            self._waiting.popleft()
                    seq.handle._fail(
                        f"Request requires {total_needed_for_chunk} KV pages but pool only has {total_pages}",
                        time.perf_counter() - seq.submitted_at,
                        seq.preempt_count,
                    )
                    continue
                need = _extra_pages_needed(seq, chunk, page_size)
                eff_headroom = headroom if (decode_count > 0 or len(scheduled) > 0) else 0
                if free_pages - reserved_pages < need + eff_headroom:
                    break
                reserved_pages += need

            with self._cond:
                if not self._waiting or self._waiting[0] is not seq:
                    break
                self._waiting.popleft()
            seq.kv_request = self.model.create_request()
            is_last = (seq.prefill_offset + chunk == seq.full_len())
            scheduled.append((seq, chunk, is_last))
            token_budget -= chunk

        if not scheduled:
            # Avoid busy-spinning when waiting requests cannot be admitted yet.
            with self._cond:
                if not self._stop_flag and not self._running_decode and not self._running_prefill:
                    self._cond.wait(timeout=0.01)
            return

        # 4. Execute one ragged/mixed batch step.
        batch_items = [
            Qwen2BatchItem(
                seq.kv_request,
                seq.slice_tokens(chunk),
                seq.params.top_k,
                seq.params.top_p,
                seq.params.temperature,
                compute_logits,
            )
            for seq, chunk, compute_logits in scheduled
        ]
        batched_tokens = sum(chunk for _, chunk, _ in scheduled)

        try:
            outputs = self.model.infer_batch(batch_items)
        except Exception as exc:
            # Roll back or fail scheduled requests cleanly without leaking pages.
            for seq, _, _ in scheduled:
                seq.release_kv()
                seq.handle._fail(
                    f"infer_batch failed: {exc}",
                    time.perf_counter() - seq.submitted_at,
                    seq.preempt_count,
                )
            self._running_decode = [s for s in self._running_decode if s.kv_request is not None]
            self._running_prefill = [s for s in self._running_prefill if s.kv_request is not None]
            return

        now = time.perf_counter()
        maxseq = int(getattr(getattr(self.model, "meta", None), "maxseq", 0))
        scheduled_ids = {s.request_id for s, _, _ in scheduled}
        next_decode: List[_SequenceState] = [s for s in self._running_decode if s.request_id not in scheduled_ids]
        next_prefill: List[_SequenceState] = [s for s in self._running_prefill if s.request_id not in scheduled_ids]

        for (seq, chunk, compute_logits), token_id in zip(scheduled, outputs):
            seq.prefill_offset += chunk
            if seq.handle.is_cancelled():
                seq.release_kv()
                self._emit_cancelled(seq)
                continue
            if not compute_logits:
                next_prefill.append(seq)
                continue

            tid = int(token_id)
            seq.generated_ids.append(tid)
            if seq.first_token_at is None:
                seq.first_token_at = now
            ttft_s = seq.first_token_at - seq.submitted_at
            comp_len = len(seq.generated_ids)

            hit_stop = tid in seq.stop_tokens
            hit_limit = comp_len >= seq.params.max_new_tokens
            hit_ctx = maxseq > 0 and seq.full_len() >= maxseq
            if hit_stop or hit_limit or hit_ctx:
                finish_reason = "stop" if hit_stop else "length"
                seq.release_kv()
                seq.handle._emit(
                    TokenOutput(
                        token_id=tid,
                        finish_reason=finish_reason,
                        prompt_tokens=len(seq.prompt_ids),
                        completion_tokens=comp_len,
                    ),
                    is_terminal=True,
                    ttft_s=ttft_s,
                    total_time_s=now - seq.submitted_at,
                    preempt_count=seq.preempt_count,
                )
            else:
                seq.handle._emit(
                    TokenOutput(
                        token_id=tid,
                        finish_reason=None,
                        prompt_tokens=len(seq.prompt_ids),
                        completion_tokens=comp_len,
                    ),
                    is_terminal=False,
                    ttft_s=ttft_s,
                    preempt_count=seq.preempt_count,
                )
                next_decode.append(seq)

        self._running_decode = next_decode
        self._running_prefill = next_prefill

        with self._cond:
            self._total_steps += 1
            self._total_batched_tokens += batched_tokens
            if len(scheduled) > self._peak_batch_size:
                self._peak_batch_size = len(scheduled)
