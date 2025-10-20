import math

from app.audio.buffer import RingBuffer, RMSMeter, resample_to_mono_16k


def test_ring_buffer_drop_and_chunk():
    rb = RingBuffer(sample_rate=16000, chunk_frames=1600, latency_budget_seconds=0.1)
    # Budget = 1600 frames
    samples = [0.1] * 2000
    dropped = rb.write(samples)
    assert dropped == 400
    assert rb.available() == 1600

    # Pop two chunks of 1600 in total (but only one available initially)
    first = rb.pop_chunk()
    assert first is not None and len(first) == 1600
    second = rb.pop_chunk()
    assert second is None

    # Write another chunk worth
    rb.write([0.2] * 1600)
    second = rb.pop_chunk()
    assert second is not None and len(second) == 1600


def test_rms_meter_constant_signal():
    m = RMSMeter(sample_rate=16000, window_seconds=0.1)
    val = 0.5
    # Feed 2000 samples
    m.update([val] * 2000)
    r = m.current_rms()
    assert abs(r - val) < 1e-6
    db = m.current_dbfs()
    assert math.isfinite(db)


def test_resample_basic_properties():
    # 100 source samples at 48kHz
    N = 100
    src = [i / (N - 1) for i in range(N)]
    out = resample_to_mono_16k(src, in_rate=48000)
    # Expected length with endpoint-inclusive mapping
    expected_len = max(1, int(round((N - 1) * (16000 / 48000))) + 1)
    assert len(out) == expected_len
    # First and last should be approximately 0 and 1
    assert abs(out[0] - 0.0) < 1e-6
    assert abs(out[-1] - 1.0) < 1e-6
