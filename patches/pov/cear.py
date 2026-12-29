"""TP2 all-reduce for LARGE (prefill) tensors through the GPU copy engines, for GPUs without P2P.

Same shared-host-memory idea as hostar.py, but the bulk data moves over the DMA engines instead of SM
loads/stores: each rank splits its partial sum into P pieces and DMAs piece i into its slot of a shared,
cudaHostRegister'ed /dev/shm buffer (D2H on a send stream), then bumps a piece counter there with
cuStreamWriteValue32, ordered after that copy. The peer's recv stream polls the counter with
cuStreamWaitValue32 (GPU front end, no SMs) and DMAs the piece in (H2D) straight into the caller's
output; one add then puts x + peer there (fp32 add, one bf16 rounding -- a+b == b+a, so both ranks get
the same, NCCL-identical sum). With P pieces the D2H of piece i+1 runs while the H2D of piece i is in
flight, so both PCIe directions are busy at once, which is where the win over NCCL's SM-driven ring is.

Eager only: the side-stream semaphores are host-memory waits, so a CUDA graph capture must stay on NCCL
(eligible() returns False while a stream is capturing).

Everything is issued with the driver API on explicit stream handles: two ctypes calls per direction per
piece instead of PyTorch dispatcher round trips, so the host thread stays far ahead of the DMA.

Protocol: both ranks split every collective identically (the plan is a function of nbytes only) and the
peer's piece count tells which piece arrived. Host slots are double-buffered by call parity: when a rank
starts call k+1 its side streams are ordered after all of call k's peer pieces, so the peer had finished
reading our parity-(k+1) slot during call k-1. Counters are 32-bit and compared with >=; they wrap after
4e9 pieces, far beyond a run.
"""
import ctypes
import mmap
import os

import torch

_libcuda = ctypes.CDLL("libcuda.so.1")


def _bind(name, argtypes):
    fn = getattr(_libcuda, name)
    fn.argtypes = argtypes
    fn.restype = ctypes.c_int
    return fn


# cuMemcpyDtoHAsync_v2(void* dstHost, CUdeviceptr srcDevice, size_t, CUstream)
_d2h = _bind("cuMemcpyDtoHAsync_v2",
             [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p])
# cuMemcpyHtoDAsync_v2(CUdeviceptr dstDevice, const void* srcHost, size_t, CUstream)
_h2d = _bind("cuMemcpyHtoDAsync_v2",
             [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p])
# cuMemHostRegister_v2(void* p, size_t, unsigned int flags)
_register = _bind("cuMemHostRegister_v2", [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint])
# cuStreamWriteValue32_v2 / cuStreamWaitValue32_v2(CUstream, CUdeviceptr, cuuint32_t, unsigned)
_write = _bind("cuStreamWriteValue32_v2",
               [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint])
_wait = _bind("cuStreamWaitValue32_v2",
              [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint])


class _Copy2D(ctypes.Structure):  # CUDA_MEMCPY2D_v2
    _fields_ = [(f"{side}{f}", t) for side in ("src", "dst") for f, t in (
        ("XInBytes", ctypes.c_size_t), ("Y", ctypes.c_size_t), ("MemoryType", ctypes.c_uint),
        ("Host", ctypes.c_void_p), ("Device", ctypes.c_uint64), ("Array", ctypes.c_void_p),
        ("Pitch", ctypes.c_size_t))] + [("WidthInBytes", ctypes.c_size_t), ("Height", ctypes.c_size_t)]


_cp2d = _bind("cuMemcpy2DAsync_v2", [ctypes.POINTER(_Copy2D), ctypes.c_void_p])


def _copy2d(dst, dpitch, dhost, src, spitch, shost, width, height, stream) -> int:
    c = _Copy2D(srcPitch=spitch, dstPitch=dpitch, WidthInBytes=width, Height=height,
                srcMemoryType=1 if shost else 2, dstMemoryType=1 if dhost else 2)  # CU_MEMORYTYPE_HOST / _DEVICE
    if shost:
        c.srcHost = src
    else:
        c.srcDevice = src
    if dhost:
        c.dstHost = dst
    else:
        c.dstDevice = dst
    return _cp2d(ctypes.byref(c), stream)


CU_STREAM_WAIT_VALUE_GEQ = 0x0
CU_MEMHOSTREGISTER_PORTABLE = 0x1
CU_MEMHOSTREGISTER_DEVICEMAP = 0x2
FLAG_BYTES = 4096
SUPPORTED = (torch.bfloat16, torch.float16, torch.float32, torch.int8, torch.uint8)  # int8: the FP8 PLE bytes (sum mod 256)
PIECE_TARGET = 384 << 10  # bytes per piece before the env piece cap (measured sweet spot)
# Host slots per rank, used round-robin by call index. The plain all_reduce() is safe with 2 (call parity).
# The split prefill overlap (pov, QWEN4_POV_SPLITS = k parts) issues per layer: attn parts 0..k-1, then
# moe part i once attn part i is finished, and finishes every moe part before the next layer. That needs
# 2k slots: before a rank reuses the slot of call j-2k it has finished a call the peer started only after
# finishing call j-2k (the previous layer's last moe part for an attn part, this layer's attn part 0 for
# a moe part), so the peer is done reading it. Plain calls in between finish at once and only add order.
SLOTS = max(4, 2 * int(os.environ.get("QWEN4_POV_SPLITS", "2")))


def shm_size(cap: int) -> int:
    size = FLAG_BYTES + 2 * SLOTS * cap
    return (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE


def create_shm(name: str, cap: int) -> None:
    """Create (zeroed) the shared host buffer; call once, before either rank constructs the class."""
    with open(f"/dev/shm/{name}", "wb") as f:
        f.truncate(shm_size(cap))


class CopyEngineAllReduce:
    """Both ranks construct this with the same shm name, after create_shm().

    cap: largest tensor in bytes (each rank owns 2 slots of cap bytes, one per call parity).
    pieces: max pieces per call (env VLLM_CE_ALLREDUCE_PIECES); a call uses about nbytes /
    PIECE_TARGET of them, never fewer than 2.
    min_bytes: the SM path's cap; smaller tensors are left to it.
    """

    def __init__(self, name: str, rank: int, cap: int, device: torch.device, pieces: int = 10,
                 min_bytes: int = 0):
        self.rank, self.cap, self.device = rank, int(cap), device
        self.pieces = max(2, int(pieces))
        self.min_bytes = int(min_bytes)
        size = shm_size(self.cap)
        fd = os.open(f"/dev/shm/{name}", os.O_RDWR)
        self.mm = mmap.mmap(fd, size)
        os.close(fd)
        self.ptr = ctypes.addressof(ctypes.c_char.from_buffer(self.mm))
        rc = _register(ctypes.c_void_p(self.ptr), size,
                       CU_MEMHOSTREGISTER_DEVICEMAP | CU_MEMHOSTREGISTER_PORTABLE)
        if rc != 0:
            raise RuntimeError(f"cuMemHostRegister({size} B) failed: {rc}")
        # with UVA a registered host address is also its device address
        self.flag_mine = self.ptr + 128 * rank
        self.flag_peer = self.ptr + 128 * (1 - rank)
        self.send_stream = torch.cuda.Stream(device)
        self.recv_stream = torch.cuda.Stream(device)
        self._send_ptr = ctypes.c_void_p(self.send_stream.cuda_stream)
        self._recv_ptr = ctypes.c_void_p(self.recv_stream.cuda_stream)
        self.calls = 0
        self.sent = 0  # pieces sent so far
        self.received = 0  # pieces received so far
        # [hcsp] explicit slot credit: after the last piece of a call each rank writes the call's number here; the
        # peer's send stream waits for it before it reuses that slot (SLOTS calls later). Makes slot reuse safe for
        # any start/finish pattern instead of relying on the SLOTS argument above.
        self.done_mine = self.ptr + 256 + 128 * rank
        self.done_peer = self.ptr + 256 + 128 * (1 - rank)

    # -- eligibility --------------------------------------------------------------------------
    def eligible(self, x: torch.Tensor) -> bool:
        nbytes = x.numel() * x.element_size()
        return (x.is_cuda and x.device == self.device and x.is_contiguous()
                and x.dtype in SUPPORTED and self.min_bytes < nbytes <= self.cap
                and not torch.cuda.is_current_stream_capturing())

    # -- piece layout -------------------------------------------------------------------------
    def pieces_for(self, nbytes: int) -> int:
        return max(2, min(self.pieces, -(-nbytes // PIECE_TARGET)))

    def _plan(self, nbytes: int, target: int = 0) -> list[tuple[int, int]]:
        """(byte offset, nbytes) per piece, 16-byte aligned so the DMAs stay aligned.

        A function of nbytes (and the per-kind piece target) only, so both ranks always split a collective the
        same way.
        """
        p = max(2, min(self.pieces, -(-nbytes // target))) if target else self.pieces_for(nbytes)
        step = -(-nbytes // p)
        step += -step % 16
        plan = []
        off = 0
        while off < nbytes:
            plan.append((off, min(step, nbytes - off)))
            off += step
        return plan

    # -- protocol -----------------------------------------------------------------------------
    def _slot(self, who: int, off: int) -> int:
        return self.ptr + FLAG_BYTES + (who * SLOTS + self.parity) * self.cap + off

    def begin(self) -> None:
        self.parity = self.calls % SLOTS
        self.calls += 1
        cur = torch.cuda.current_stream(self.device)
        # both side streams ordered after everything the caller had queued (x and out ready, and
        # the peer is done reading this slot -- see SLOTS)
        self.send_stream.wait_stream(cur)
        self.recv_stream.wait_stream(cur)
        if self.calls > SLOTS:
            rc = _wait(self._send_ptr, self.done_peer, (self.calls - SLOTS) & 0xFFFFFFFF,
                       CU_STREAM_WAIT_VALUE_GEQ)
            assert rc == 0, f"ceAR credit wait failed: {rc}"

    def _credit(self) -> None:
        """Post this call's number for the peer. EVERY call that ran begin() must end with this, after its last H2D:
        the peer's send stream waits for it SLOTS calls later, so a missing credit is a deadlock."""
        rc = _write(self._recv_ptr, self.done_mine, self.calls & 0xFFFFFFFF, 0)
        assert rc == 0, f"ceAR credit write failed: {rc}"

    def end(self) -> None:
        """The sends must be done before their sources (x) can be recycled."""
        torch.cuda.current_stream(self.device).wait_stream(self.send_stream)

    def start(self, x: torch.Tensor):
        """Issue the copies of one all-reduce and return a handle; the caller's stream is not blocked.
        finish(handle) returns x + peer(x). Calls must be started in the same order on both ranks."""
        nbytes = x.numel() * x.element_size()
        if nbytes > self.cap:
            raise ValueError(f"ceAR: {nbytes} B tensor exceeds the {self.cap} B cap")
        out = torch.empty_like(x)
        xp, op = x.data_ptr(), out.data_ptr()
        self.begin()
        # Send before recv, piece by piece: queueing every D2H first would delay the first H2D by
        # the send batch and leave the PCIe read direction idle at the start of the call.
        for off, nb in self._plan(nbytes):
            rc = _d2h(ctypes.c_void_p(self._slot(self.rank, off)), xp + off, nb, self._send_ptr)
            self.sent += 1
            rc |= _write(self._send_ptr, self.flag_mine, self.sent & 0xFFFFFFFF, 0)
            assert rc == 0, f"ceAR send failed: {rc}"
            self.received += 1
            rc = _wait(self._recv_ptr, self.flag_peer, self.received & 0xFFFFFFFF,
                       CU_STREAM_WAIT_VALUE_GEQ)
            rc |= _h2d(op + off, ctypes.c_void_p(self._slot(1 - self.rank, off)), nb,
                       self._recv_ptr)
            assert rc == 0, f"ceAR recv failed: {rc}"
        self._credit()
        recv_done = torch.cuda.Event()
        recv_done.record(self.recv_stream)
        send_done = torch.cuda.Event()
        send_done.record(self.send_stream)
        return out, x, recv_done, send_done

    def finish(self, handle) -> torch.Tensor:
        out, x, recv_done, send_done = handle
        cur = torch.cuda.current_stream(self.device)
        cur.wait_event(recv_done)  # every piece is in out
        out.add_(x)  # fp32 add, rounded once: bit-identical to NCCL's two-rank sum
        cur.wait_event(send_done)  # x may be recycled only after its D2H copies
        return out

    # -- [hcsp] token-sharded halves of an all-reduce (QWEN4_POV_HCSP, patches/pov/model.py) ----------------------
    # start_rs(x, own, peer): reduce-scatter over rows. Sends x[peer rows], receives the peer's x[own rows];
    #   finish_rs() = x[own] + received (fp32 add, one bf16 rounding: the same rows of all_reduce(x), bit for bit).
    # start_ag(out, own, peer): all-gather in place. Sends out[own], receives into out[peer]. Pure copies.
    # The two together move the same bytes as one all_reduce(x). They are used in a ring over two streams: the main
    # stream S produces x and calls start_rs, the HC stream H calls finish_rs, computes and calls start_ag, S calls
    # finish_ag and computes the next x. No record_stream (it would hold blocks until the GPU catches up with the
    # host); instead the handles keep every tensor alive until its owner stream has waited past the other's last use:
    #   finish_ag on S waits for H's work, so it may drop what H read (keep of start_ag: x, received rows, ...);
    #   finish_rs on H waits for S's work, so it may drop what S read (keep of start_rs: the last handle's out).
    HCSP_PIECE = int(os.environ.get("QWEN4_POV_HCSP_PIECE", str(1 << 20)))

    def _xfer(self, send_ptr: int, send_nb: int, recv_ptr: int, recv_nb: int):
        if max(send_nb, recv_nb) > self.cap:
            raise ValueError(f"ceSP: {max(send_nb, recv_nb)} B exceeds the {self.cap} B cap")
        self.begin()
        sp, rp = self._plan(send_nb, self.HCSP_PIECE), self._plan(recv_nb, self.HCSP_PIECE)
        for i in range(max(len(sp), len(rp))):
            if i < len(sp):
                off, nb = sp[i]
                rc = _d2h(ctypes.c_void_p(self._slot(self.rank, off)), send_ptr + off, nb, self._send_ptr)
                self.sent += 1
                rc |= _write(self._send_ptr, self.flag_mine, self.sent & 0xFFFFFFFF, 0)
                assert rc == 0, f"ceSP send failed: {rc}"
            if i < len(rp):
                off, nb = rp[i]
                self.received += 1
                rc = _wait(self._recv_ptr, self.flag_peer, self.received & 0xFFFFFFFF, CU_STREAM_WAIT_VALUE_GEQ)
                rc |= _h2d(recv_ptr + off, ctypes.c_void_p(self._slot(1 - self.rank, off)), nb, self._recv_ptr)
                assert rc == 0, f"ceSP recv failed: {rc}"
        self._credit()
        recv_done, send_done = torch.cuda.Event(), torch.cuda.Event()
        recv_done.record(self.recv_stream)
        send_done.record(self.send_stream)
        return recv_done, send_done

    def start_rs(self, x: torch.Tensor, own: tuple[int, int], peer: tuple[int, int], keep=()):
        assert x.is_contiguous()
        got = torch.empty_like(x[own[0]:own[1]])
        row = x.shape[1] * x.element_size()
        done = self._xfer(x.data_ptr() + peer[0] * row, (peer[1] - peer[0]) * row,
                          got.data_ptr(), (own[1] - own[0]) * row)
        return got, x, own, done, keep

    def finish_rs(self, handle, add: bool = True):
        """((x[own], received rows), keep for start_ag); add=True: (x[own] + received, keep)."""
        got, x, own, done, prev = handle
        cur = torch.cuda.current_stream(self.device)
        cur.wait_event(done[0])  # recv_stream waited for x's producer at begin(), so x is ready too
        cur.wait_event(done[1])
        for p in prev:  # earlier all-gathers whose out S has consumed: also past their D2H copies
            if isinstance(p, torch.cuda.Event):
                cur.wait_event(p)
        mine = x[own[0]:own[1]]
        return (torch.add(got, mine) if add else (mine, got)), (x, got)

    def start_ag(self, out: torch.Tensor, own: tuple[int, int], peer: tuple[int, int], keep=()):
        assert out.is_contiguous()
        row = out.shape[1] * out.element_size()
        done = self._xfer(out.data_ptr() + own[0] * row, (own[1] - own[0]) * row,
                          out.data_ptr() + peer[0] * row, (peer[1] - peer[0]) * row)
        return out, done, keep

    def finish_ag(self, handle):
        """(out, keep for the start_rs that follows its use on this stream)."""
        out, done, _ = handle
        torch.cuda.current_stream(self.device).wait_event(done[0])  # recv_stream waited for H at begin()
        return out, (out, done[1])

    # -- [ceAG] all-gather (opt-in, VLLM_CE_ALLGATHER=1; also in hostar_ce/cear.py, which this file replaces when
    # pov is listed): same pieces, slots, counters and call order as all_reduce, but each H2D lands in the peer's
    # half of the output and this rank's half is a device copy. Pure copies: bit-identical to NCCL's all-gather.
    # A plain call (finished before it returns), so it only adds order to the SLOTS argument above.
    gather_min = 0
    GATHER_PIECE = int(os.environ.get("VLLM_CE_ALLGATHER_PIECE", "0"))  # bytes per gather piece (0: as all_reduce)

    def eligible_gather(self, x: torch.Tensor) -> bool:
        return (os.environ.get("VLLM_CE_ALLGATHER", "0") == "1" and self.eligible(x)
                and x.numel() * x.element_size() > self.gather_min)

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        """[2, *x.shape] = (rank 0's x, rank 1's x)."""
        nbytes = x.numel() * x.element_size()
        if nbytes > self.cap:
            raise ValueError(f"ceAG: {nbytes} B tensor exceeds the {self.cap} B cap")
        out = torch.empty((2,) + tuple(x.shape), dtype=x.dtype, device=x.device)
        xp, op = x.data_ptr(), out[1 - self.rank].data_ptr()
        self.begin()
        for off, nb in self._plan(nbytes, self.GATHER_PIECE):
            rc = _d2h(ctypes.c_void_p(self._slot(self.rank, off)), xp + off, nb, self._send_ptr)
            self.sent += 1
            rc |= _write(self._send_ptr, self.flag_mine, self.sent & 0xFFFFFFFF, 0)
            assert rc == 0, f"ceAG send failed: {rc}"
            self.received += 1
            rc = _wait(self._recv_ptr, self.flag_peer, self.received & 0xFFFFFFFF,
                       CU_STREAM_WAIT_VALUE_GEQ)
            rc |= _h2d(op + off, ctypes.c_void_p(self._slot(1 - self.rank, off)), nb,
                       self._recv_ptr)
            assert rc == 0, f"ceAG recv failed: {rc}"
        self._credit()
        cur = torch.cuda.current_stream(self.device)
        out[self.rank].copy_(x)
        cur.wait_stream(self.recv_stream)
        self.end()
        return out

    # -- [lmpipe] lm_head projection pipelined with its all-gather (QWEN4_LMHEAD_PIPE, pov env) ------------------
    # The projection runs as a few vocabulary slices of shrinking size; each slice's logits leave through the copy
    # engines while the next slices are computed, so only the small last slice's transfer extends the step. Every GEMM
    # and every H2D writes straight into its columns of the final [M, 2V] tensor (pitched 2-D copies), so there is no
    # gather buffer and no reshape copy either. Same slots, counters and call order as all_gather (one call, a fixed
    # list of pieces per shape), so the SLOTS argument above is unchanged.
    LMPIPE_PIECE = int(os.environ.get("QWEN4_LMHEAD_PIECE", "200000"))

    def head_gather(self, h: torch.Tensor, weight: torch.Tensor, slices) -> torch.Tensor | None:
        """[M, 2 * V] = all-gather over dim 1 of h @ weight.T ([M, K] x [V, K]), or None when not applicable.
        slices: rows of weight per slice (sum = V). The decision depends on shapes and settings only, so both ranks
        take the same path."""
        if (h.dim() != 2 or not h.is_cuda or h.dtype != weight.dtype or h.dtype not in SUPPORTED
                or not 1 <= h.shape[0] <= 64 or torch.cuda.is_current_stream_capturing()):
            return None
        m, v, es = h.shape[0], weight.shape[0], h.element_size()
        if sum(slices) != v or m * v * es > self.cap:
            return None
        h = h.contiguous()
        out = torch.empty((m, 2 * v), dtype=h.dtype, device=h.device)
        base, pitch = out.data_ptr(), 2 * v * es
        cur = torch.cuda.current_stream(self.device)
        self.begin()
        lo = 0
        for n in slices:
            c0 = self.rank * v + lo
            torch.mm(h, weight[lo:lo + n].t(), out=out[:, c0:c0 + n])
            self.send_stream.wait_event(cur.record_event())  # this slice is computed
            # large slices leave in several pieces (<= LMPIPE_PIECE bytes), so their H2D overlaps their own D2H
            k = max(1, -(-m * n * es // self.LMPIPE_PIECE))
            q = -(-n // k // 64) * 64
            for a in range(lo, lo + n, q):
                w = min(q, lo + n - a) * es
                off = m * a * es
                rc = _copy2d(self._slot(self.rank, off), w, True, base + (self.rank * v + a) * es, pitch, False, w, m,
                             self._send_ptr)
                self.sent += 1
                rc |= _write(self._send_ptr, self.flag_mine, self.sent & 0xFFFFFFFF, 0)
                assert rc == 0, f"lmpipe send failed: {rc}"
                self.received += 1
                rc = _wait(self._recv_ptr, self.flag_peer, self.received & 0xFFFFFFFF, CU_STREAM_WAIT_VALUE_GEQ)
                rc |= _copy2d(base + ((1 - self.rank) * v + a) * es, pitch, False, self._slot(1 - self.rank, off), w,
                              True, w, m, self._recv_ptr)
                assert rc == 0, f"lmpipe recv failed: {rc}"
            lo += n
        self._credit()  # every begin() needs one: a later call waits for this number before it reuses the slot
        cur.wait_stream(self.recv_stream)
        self.end()
        return out

    def all_reduce(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        """out = x + peer(x), bit-identical to NCCL's two-rank sum."""
        if out is not None and out.data_ptr() == x.data_ptr():
            raise ValueError("ceAR is out-of-place: out must not alias x")
        res = self.finish(self.start(x))
        if out is not None:
            out.copy_(res)
            return out
        return res
