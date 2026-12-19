"""Krea 2 profiling runtime. Keep workbench sampling exact and isolate performance options."""
import time
from concurrent.futures import ThreadPoolExecutor
from statistics import median


def cache_plan(sizes, free):
    """Protect 7 GiB of render headroom. Keep early search prompts first when only a subset fits."""
    budget = min(2 * 2**30, max(0, free - 7 * 2**30))
    selected = []
    for i, size in enumerate(sizes):
        if 0 < size <= budget:
            selected.append(i)
            budget -= size
    return selected


def reserve(engine, texts, conditions):
    """Never pin activations across adapters. Only the raw text encoder output is shared across trials."""
    import torch
    device = getattr(engine, "device", None)
    if not device or torch.device(device).type != "cuda" or not torch.cuda.is_available():
        return {}
    if not conditions or len(texts) != len(conditions) or any(not isinstance(c, dict) for c in conditions):
        return {}
    if "5090" not in torch.cuda.get_device_name(device) or getattr(engine, "lowmem", False):
        return {}
    if getattr(getattr(engine, "dit", None), "blocks_to_swap", 0):
        return {}
    tensors = [v for c in conditions for v in c.values()]
    if not all(torch.is_tensor(v) for v in tensors):
        return {}
    sizes = [sum(t.numel() * t.element_size() for t in c.values()) for c in conditions]
    selected = cache_plan(sizes, torch.cuda.mem_get_info(device)[0])
    if not selected:
        return {}
    # Krea 2's existing per-render fusion and RoPE cache is reset on each new image.
    try:
        ready = {texts[i]: {k: v.to(device) for k, v in conditions[i].items()} for i in selected}
    except torch.cuda.OutOfMemoryError:
        return {}
    engine.driver.compact_transfer = True
    return ready


class Runtime:
    def __init__(self, engine, job, data):
        self.engine = engine
        self.job = job
        self.data = data
        self.active = job["auto"]["version"] in (3, 4)
        self.journal = None
        self.worker = None
        self.contexts = {}
        self.gpu_times = []
        self.score_times = []
        self.start = time.perf_counter()
        self.telemetry = data["telemetry"] = dict(resident_prompts=0, cache_hits=0, generated=0, released=0)
        if self.active and job["auto"].get("resume") and job.get("profiles_dir"):
            from fizgig.krea2.profile_journal import Journal
            self.journal = Journal(job)

    def prepare(self, texts, size):
        start = time.perf_counter()
        texts = list(dict.fromkeys(texts))
        conditions = self.engine.encode(texts, size=(size, size))
        if self.active:
            self.contexts = reserve(self.engine, texts, conditions)
            self.worker = ThreadPoolExecutor(1, thread_name_prefix="krea2-score")
        cache_bytes = sum(t.numel() * t.element_size() for c in self.contexts.values() for t in c.values())
        self.telemetry.update(resident_prompts=len(self.contexts), cache_mib=round(cache_bytes / 2**20, 1),
                              prompts=len(texts), encode_seconds=round(time.perf_counter()-start, 3))

    def generate(self, state, seed, text, size):
        if self.contexts:
            # A second application can claim memory between previews. Release only our optional cache.
            import torch
            free = torch.cuda.mem_get_info(self.engine.device)[0]
            low = self.telemetry.get("lowest_free_mib", free // 2**20)
            self.telemetry["lowest_free_mib"] = min(low, free // 2**20)
            if free < 5 * 2**30:
                self.telemetry["released"] = len(self.contexts)
                self.contexts.clear()
                torch.cuda.empty_cache()
        options = {"override_ctx": self.contexts[text]} if text in self.contexts else {}
        start = time.perf_counter()
        image = self.engine.generate_preview(state, seed=seed, prompt=text, width=size, height=size, **options)
        self.gpu_times.append(time.perf_counter() - start)
        self.telemetry["generated"] += 1
        return image

    def score(self, fn, *args):
        def run():
            start = time.perf_counter()
            output = fn(*args)
            self.score_times.append(time.perf_counter() - start)
            return output
        if self.worker:
            return self.worker.submit(run).result
        result = run()
        return lambda: result

    def close(self, completed):
        self.contexts.clear()
        if self.worker:
            self.worker.shutdown(wait=True)
            self.worker = None
        if self.journal:
            self.telemetry["cache_hits"] = self.journal.hits
            if completed:
                self.journal.state("complete")
        self.telemetry.update(seconds=round(time.perf_counter() - self.start, 2),
                              median_render_ms=round(1000 * median(self.gpu_times), 1) if self.gpu_times else None,
                              median_score_ms=round(1000 * median(self.score_times), 1) if self.score_times else None)
        if self.active:
            import torch
            if torch.cuda.is_available():
                self.telemetry["peak_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
