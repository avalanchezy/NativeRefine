"""Actual call counts and synchronized timing; caller defines measurement scope."""
from collections import Counter,defaultdict
from contextlib import contextmanager
import time
import numpy as np
import torch


class CostLedger:
    def __init__(self):
        self.calls=Counter();self.views=0;self.pixels=0;self.tokens=0
        self.times=defaultdict(list);self.peak_allocated=0;self.peak_reserved=0

    def record(self,operator,*,views=0,pixels=0,tokens=0):
        self.calls[operator]+=1;self.views+=views;self.pixels+=pixels;self.tokens+=tokens

    @contextmanager
    def time(self,name,device='cuda'):
        cuda=torch.device(device).type=='cuda'
        if cuda:torch.cuda.synchronize(device);torch.cuda.reset_peak_memory_stats(device)
        start=time.perf_counter()
        try:yield
        finally:
            if cuda:
                torch.cuda.synchronize(device)
                self.peak_allocated=max(self.peak_allocated,torch.cuda.max_memory_allocated(device))
                self.peak_reserved=max(self.peak_reserved,torch.cuda.max_memory_reserved(device))
            self.times[name].append(time.perf_counter()-start)

    def summary(self):
        return dict(calls=dict(self.calls),views=self.views,processed_pixels=self.pixels,tokens=self.tokens,
                    peak_allocated_bytes=self.peak_allocated,peak_reserved_bytes=self.peak_reserved,
                    timing={key:dict(n=len(vals),median_seconds=float(np.median(vals)),p95_seconds=float(np.percentile(vals,95)))
                            for key,vals in self.times.items()})
